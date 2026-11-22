import asyncio
import json
import os
from pathlib import Path
import struct
import time
import unittest

from iris_agent.runtime import Rejected
from iris_agent.sitl import SitlBody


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

    async def request(self):
        for _ in range(100):
            p = self.root / 'request.json'
            if p.exists():
                return json.loads(p.read_bytes())
            await asyncio.sleep(.005)
        self.fail('expected a request from the body adapter')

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
        task = asyncio.create_task(self.client.look(action_id='a1', yaw_delta_deg=30.))
        req = await self.request()
        self.assertEqual(req['op'], 'yaw')
        self.assertAlmostEqual(req['yaw_deg'], -165.)
        self.publish(request_id='other', state='ok', mode='turning', stamp_ns=103)
        self.assertFalse(task.done())
        self.publish(request_id=req['id'], state='ok', stamp_ns=130, finished_ns=129, yaw_deg=-165.)
        receipt = await asyncio.wait_for(task, 1.)
        self.assertEqual((receipt.action_id, receipt.finished_ns, receipt.settled), ('a1', 129, True))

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
            await self.client.look(action_id='a1', yaw_delta_deg=20.)
        self.assertFalse((self.root / 'request.json').exists())

    async def test_rejected_capture_does_not_read_asset_files(self):
        task = asyncio.create_task(self.client.observe(after_ns=100, pose_epoch='test-origin'))
        req = await self.request()
        self.publish(request_id=req['id'], state='error', error='pose not synchronized')
        with self.assertRaisesRegex(Rejected, 'pose not synchronized'):
            await asyncio.wait_for(task, 1.)
