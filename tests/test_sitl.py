import asyncio
import json
import os
from pathlib import Path
import struct
import time
import unittest

from su17_agent.sitl import SitlBody
from su17_agent.tools import MOTION_METRICS, Rejected, UnverifiedMotion


class TestSitlBody(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from shutil import rmtree
        from uuid import uuid4

        self.root = Path(__file__).resolve().parent / f'.sitl-test-{uuid4().hex}'
        # Inherit Windows workspace permissions, while keeping the Linux mailbox private.
        self.root.mkdir(mode=0o700 if os.name != 'nt' else 0o777)
        self.addCleanup(rmtree, self.root)
        self.client = SitlBody(self.root, poll_seconds=.005)
        self.state = dict(ready=True, mode='airborne_hold', stamp_ns=100, pose_valid=True,
                          pose_epoch='test-origin', yaw_deg=165., position_m=[.1, .2, -.9],
                          position_hold_confirmed=True, action_authorized=True)
        self.publish()

    def publish(self, **changes):
        data = dict(self.state, **changes)
        temp = self.root / '.status.tmp'
        temp.write_text(json.dumps(data), encoding='utf-8')
        temp.replace(self.root / 'status.json')

    async def request(self, after=None):
        for _ in range(100):
            p = self.root / 'request.json'
            if p.exists():
                data = json.loads(p.read_bytes())
                if data['id'] != after:
                    return data
            await asyncio.sleep(.005)
        self.fail('expected a request from the body adapter')

    def finish(self, req, *, yaw=165., position=None):
        if position is None:
            position = self.state['position_m']
        motion = dict(start_position_m=self.state['position_m'], target_position_m=position,
                      end_position_m=position, start_yaw_deg=self.state['yaw_deg'], target_yaw_deg=yaw,
                      end_yaw_deg=yaw, **dict.fromkeys(MOTION_METRICS, 0.))
        self.publish(request_id=req['id'], state='ok', stamp_ns=130, finished_ns=129,
                     yaw_deg=yaw, position_m=position, motion=motion)

    async def test_capture_stores_rgb_and_little_endian_depth(self):
        task = asyncio.create_task(self.client.observe(after_ns=100, pose_epoch='test-origin'))
        req = await self.request()
        self.assertEqual((req['op'], req['after_ns'], req['pose_epoch']), ('capture', 100, 'test-origin'))
        parent = self.root / 'frames' / req['id']
        parent.mkdir(parents=True)
        rgb = b'\xff\xd8\xff\xd9'
        (parent / 'rgb.jpg').write_bytes(rgb)
        (parent / 'depth.f32le').write_bytes(struct.pack('<4f', 1.25, 2.5, 3.75, 5.))
        transform = [[float(i == j) for j in range(4)] for i in range(4)]
        self.publish(request_id=req['id'], state='ok', stamp_ns=102,
                     frame=dict(id=req['id'], stamp_ns=101, pose_epoch='test-origin', width=2, height=2,
                                fx=2., fy=2., cx=.5, cy=.5, camera_to_local=transform))
        frame = await asyncio.wait_for(task, 1.)
        self.assertEqual(frame.stamp_ns, 101)
        self.assertEqual(frame.depth_m, (1.25, 2.5, 3.75, 5.))
        self.assertEqual(frame.image_jpeg, rgb)

    async def test_yaw_waits_for_matching_completion(self):
        task = asyncio.create_task(self.client.turn(action_id='a1', yaw_delta_deg=30.))
        req = await self.request()
        self.assertEqual((req['op'], req['pose_epoch']), ('yaw', 'test-origin'))
        self.assertAlmostEqual(req['yaw_deg'], -165.)
        self.publish(request_id='other', state='ok', mode='turning', stamp_ns=103)
        await asyncio.sleep(.012)
        self.assertFalse(task.done())
        self.finish(req, yaw=-165.)
        receipt = await asyncio.wait_for(task, 1.)
        self.assertEqual((receipt.action_id, receipt.finished_ns, receipt.settled), ('a1', 129, True))
        self.assertEqual((receipt.request_id, receipt.heading_deg), (req['id'], -165.))
        self.assertEqual(receipt.metrics, dict.fromkeys(MOTION_METRICS, 0.))

    async def test_absolute_turn_wraps_and_uses_one_bounded_mailbox_request(self):
        for yaw, goal, expected in ((-10., 10., 10.), (165., 250., -150.), (0., 180., -45.)):
            with self.subTest(yaw=yaw, goal=goal):
                self.state['yaw_deg'] = yaw
                self.publish()
                previous = json.loads((self.root / 'request.json').read_bytes())['id'] if yaw != -10. else None
                task = asyncio.create_task(self.client.turn(action_id='a1', target_heading_deg=goal))
                req = await self.request(after=previous)
                self.assertEqual((req['op'], req['pose_epoch'], req['yaw_deg']), ('yaw', 'test-origin', expected))
                self.finish(req, yaw=expected)
                self.assertEqual((await task).target_heading_deg, expected)
                self.assertEqual(await self.request(), req)

    async def test_move_disabled_by_default_and_checks_box_before_sending(self):
        displacement = dict(action_id='a2', front_m=.3, right_m=0., up_m=0.)
        self.assertFalse((await self.client.state()).translation_authorized)
        with self.assertRaisesRegex(Rejected, 'disabled'):
            await self.client.move(**displacement)
        self.state.update(move_enabled=True, yaw_deg=0., startup_box_m={'min': [-1, -1, -2], 'max': [.3, 1, 0]})
        self.publish()
        with self.assertRaisesRegex(Rejected, 'outside the startup box'):
            await self.client.move(**displacement)
        self.assertFalse((self.root / 'request.json').exists())
        task = asyncio.create_task(self.client.move(**(displacement | {'front_m': .15})))
        req = await self.request()
        self.assertEqual(req, dict(id=req['id'], op='move_body', pose_epoch='test-origin',
                                   front_m=.15, right_m=0., up_m=0.))
        self.finish(req, yaw=0., position=[.25, .2, -.9])
        receipt = await task
        self.assertEqual((receipt.operation, receipt.position_m), ('move', (.25, .2, -.9)))

    async def test_cancelling_motion_replaces_request_and_stop_waits_for_actual_feedback(self):
        motion = asyncio.create_task(self.client.turn(action_id='a1', yaw_delta_deg=30.))
        req = await self.request()
        self.publish(request_id=req['id'], state='pending', stamp_ns=103, mode='turning', position_hold_confirmed=False)
        motion.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await motion
        stop_req = await self.request(after=req['id'])
        self.assertEqual(stop_req, dict(id=stop_req['id'], op='stop'))
        stopped = asyncio.create_task(self.client.stop())
        self.publish(request_id=req['id'], state='ok', stamp_ns=110)
        await asyncio.sleep(.012)
        self.assertFalse(stopped.done())
        self.assertEqual(await self.request(), stop_req)
        self.finish(stop_req, yaw=168.)
        receipt = await asyncio.wait_for(stopped, 1.)
        self.assertEqual((receipt.request_id, receipt.operation, receipt.heading_deg), (stop_req['id'], 'stop', 168.))

    async def test_stop_preempts_without_waiting_for_the_motion_lock(self):
        motion = asyncio.create_task(self.client.turn(action_id='a1', yaw_delta_deg=30.))
        req = await self.request()
        stopped = asyncio.create_task(self.client.stop())
        stop_req = await self.request(after=req['id'])
        self.assertEqual(stop_req['op'], 'stop')
        with self.assertRaisesRegex(Rejected, 'preempted'):
            await motion
        self.finish(stop_req)
        self.assertTrue((await stopped).settled)

    async def test_sim_deadline_and_stalled_clock_replace_motion_with_stop(self):
        for stamp, message in ((12_000_000_001, 'simulation deadline'), (100, 'clock stalled')):
            with self.subTest(stamp=stamp):
                self.client = SitlBody(self.root, poll_seconds=.005, stall_seconds=.05)
                self.publish()
                p = self.root / 'request.json'
                previous = json.loads(p.read_bytes())['id'] if p.exists() else None
                task = asyncio.create_task(self.client.turn(action_id='a1', yaw_delta_deg=30.))
                req = await self.request(after=previous)
                self.publish(request_id=req['id'], state='pending', stamp_ns=stamp)
                with self.assertRaisesRegex(UnverifiedMotion, message):
                    await asyncio.wait_for(task, 1.)
                self.assertEqual((await self.request(after=req['id']))['op'], 'stop')

    async def test_status_ok_without_actual_receipt_is_not_success(self):
        task = asyncio.create_task(self.client.turn(action_id='a1', yaw_delta_deg=30.))
        req = await self.request()
        self.publish(request_id=req['id'], state='ok', stamp_ns=130, finished_ns=129, yaw_deg=-165.)
        with self.assertRaisesRegex(UnverifiedMotion, 'confirmed actual turn'):
            await asyncio.wait_for(task, 1.)
        self.assertEqual((await self.request(after=req['id']))['op'], 'stop')

    async def test_matching_rejection_while_in_confirmed_hold_does_not_issue_stop(self):
        task = asyncio.create_task(self.client.turn(action_id='a1', yaw_delta_deg=30.))
        req = await self.request()
        self.publish(request_id=req['id'], state='error', error='known policy rejection', stamp_ns=120)
        with self.assertRaisesRegex(Rejected, 'known policy rejection'):
            await asyncio.wait_for(task, 1.)
        self.assertEqual(await self.request(), req)

    async def test_wait_for_ready_or_stop(self):
        self.publish(ready=False, mode='starting')
        waiting = asyncio.create_task(self.client.wait_ready(.4))
        await asyncio.sleep(.01)
        self.assertFalse(waiting.done())
        self.publish()
        self.assertTrue((await waiting).position_hold_confirmed)
        self.publish(ready=False, mode='failsafe')
        with self.assertRaisesRegex(Rejected, 'before it was ready'):
            await self.client.wait_ready(.4)

    async def test_stale_state_removes_authority(self):
        old = time.time() - 20
        os.utime(self.root / 'status.json', (old, old))
        state = await self.client.state()
        self.assertEqual(state.mode, 'unavailable')
        self.assertFalse(state.action_authorized)
        with self.assertRaises(Rejected):
            await self.client.turn(action_id='a1', yaw_delta_deg=20.)
        self.assertFalse((self.root / 'request.json').exists())

    async def test_rejected_capture_does_not_read_asset_files(self):
        task = asyncio.create_task(self.client.observe(after_ns=100, pose_epoch='test-origin'))
        req = await self.request()
        self.publish(request_id=req['id'], state='error', error='pose not synchronized')
        with self.assertRaisesRegex(Rejected, 'pose not synchronized'):
            await asyncio.wait_for(task, 1.)
