import asyncio
from dataclasses import replace
from io import StringIO
import json
import threading
import unittest

from iris_agent.observation import Frame
from iris_agent.runtime import ActionReceipt, Agent, BodyState, Limits


def call(name, **arguments):
    return dict(name=name, arguments=arguments)


class ScriptedModel:
    def __init__(self, *steps):
        self.steps = iter(steps)
        self.requests = []

    def decide(self, context, *, tools, image, timeout):
        self.requests.append((context, {tool['function']['name'] for tool in tools}, image))
        step = next(self.steps)
        return step(context) if callable(step) else step


class FakeBody:
    def __init__(self):
        self.current = BodyState('airborne_hold', True, 'p1', 100, 0., (0., 0., 1.), True, True)
        self.turns = []
        self.holds = 0
        self.frames = 0
        self.force_bad_receipt = False
        self.old_frame = False
        self.on_look = None

    async def state(self):
        return self.current

    async def observe(self, *, after_ns, pose_epoch):
        self.frames += 1
        self.current = replace(self.current, stamp_ns=after_ns+2)
        camera_to_local = ((0., 0., 1., 0.), (-1., 0., 0., 0.),
                           (0., -1., 0., 1.), (0., 0., 0., 1.))
        return Frame(f'f{self.frames}', after_ns+1 if not self.old_frame else after_ns, pose_epoch,
                     16, 16, b'\xff\xd8\xff\xd9', (2.,)*256, 16., 16., 7.5, 7.5, camera_to_local)

    async def look(self, *, action_id, yaw_delta_deg):
        self.turns.append((action_id, yaw_delta_deg))
        if self.on_look:
            await self.on_look()
        self.current = replace(self.current, heading_deg=self.current.heading_deg+yaw_delta_deg,
                               stamp_ns=self.current.stamp_ns+10)
        return ActionReceipt(action_id, self.current.stamp_ns, self.current.heading_deg,
                             not self.force_bad_receipt)

    async def hold(self):
        self.holds += 1
        return self.current


class TestAgent(unittest.IsolatedAsyncioTestCase):
    async def test_observe_measure_from_empty_memory_and_next_task_resets(self):
        m = ScriptedModel(call('observe'), call('measure', frame_id='f1', roi=[.1, .1, .9, .9]),
                          call('finish', status='completed', summary='已拍摄并测距', evidence_ids=['c2','f1']),
                          call('finish', status='unsupported', summary='没有抓取工具', evidence_ids=[]))
        body = FakeBody()
        agent = Agent(m, body)
        r = await agent.run('拍一张前方图并量距离')
        self.assertEqual(r['status'], 'completed', agent.history())
        self.assertEqual(r['evidence_ids'], ['c2', 'f1'])
        self.assertEqual(m.requests[0][0]['memory'], {'observations': [], 'evidence': []})
        self.assertIsNone(m.requests[0][2])
        self.assertIsNotNone(m.requests[1][2])
        self.assertIsNone(m.requests[2][2])
        self.assertIn('range_m', m.requests[2][0]['last_tool'])
        self.assertNotIn('move_relative', m.requests[0][1])
        report = StringIO()
        agent.write_audit(report)
        events = [json.loads(line) for line in report.getvalue().splitlines()]
        self.assertEqual(events[-1]['result'], json.loads(json.dumps(r)))
        self.assertEqual(body.turns, [])
        r2 = await agent.run('把纸箱搬过来')
        self.assertEqual(r2['status'], 'unsupported')
        self.assertNotEqual(r2['task_id'], r['task_id'])
        self.assertEqual(m.requests[3][0]['memory']['observations'], [])

    async def test_turn_then_capture_uses_flight_receipt(self):
        m = ScriptedModel(call('look', yaw_delta_deg=-30), call('observe', after_action_id='a1'),
                          call('finish', status='completed', summary='已拍摄', evidence_ids=['a1', 'a1']))
        body = FakeBody()
        agent = Agent(m, body)
        result = await agent.run('向左转，然后拍一张照片')
        self.assertEqual(result['status'], 'completed', agent.history())
        self.assertEqual(body.turns, [('a1', -30)])
        self.assertEqual(result['evidence_ids'], ['a1', 'f1'])
        action = m.requests[1][0]['last_tool']
        frame = m.requests[2][0]['memory']['observations'][0]
        self.assertGreater(frame['stamp_ns'], action['finished_ns'])
        self.assertTrue(result['body']['position_hold_confirmed'])

    async def test_cancellation_drops_late_model_turn(self):
        started, released = asyncio.Event(), threading.Event()
        loop = asyncio.get_running_loop()

        def delayed(_):
            loop.call_soon_threadsafe(started.set)
            released.wait(1.)
            return call('look', yaw_delta_deg=25)

        body = FakeBody()
        a = Agent(ScriptedModel(delayed), body)
        run = asyncio.create_task(a.run('观察右边'))
        try:
            await asyncio.wait_for(started.wait(), 1.)
            self.assertTrue(await a.cancel(a.task_id))
            self.assertEqual((await asyncio.wait_for(run, 1.))['status'], 'cancelled')
            self.assertFalse(body.turns)
        finally:
            released.set()

    async def test_cancel_active_turn_requests_hold(self):
        body = FakeBody()
        entered = asyncio.Event()
        interrupted = asyncio.Event()

        async def delay():
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                interrupted.set()

        body.on_look = delay
        a = Agent(ScriptedModel(call('look', yaw_delta_deg=20)), body)
        run = asyncio.create_task(a.run('转一点'))
        await asyncio.wait_for(entered.wait(), 1.)
        self.assertTrue(await a.cancel(a.task_id))
        r = await asyncio.wait_for(run, 1.)
        self.assertEqual(r['status'], 'cancelled')
        self.assertEqual(body.holds, 1)
        self.assertTrue(interrupted.is_set())

    async def test_timeout_and_unverified_turn_are_not_success(self):
        def delayed(_):
            released.wait(.5)
            return call('look', yaw_delta_deg=-20)

        released = threading.Event()
        body = FakeBody()
        try:
            r = await Agent(ScriptedModel(delayed), body, Limits(model_seconds=.05)).run('看看')
            self.assertEqual(r['reason'], 'model_timeout')
            self.assertEqual(body.turns, [])
        finally:
            released.set()
        body.force_bad_receipt = True
        model = ScriptedModel(call('look', yaw_delta_deg=-20))
        r = await Agent(model, body).run('转一下')
        self.assertEqual(r['reason'], 'turn_unverified')
        self.assertEqual(body.holds, 1)

    async def test_wrong_frame_time_and_forged_evidence_are_rejected(self):
        body = FakeBody()
        body.old_frame = True
        m = ScriptedModel(call('observe'), call('finish', status='completed', summary='成功', evidence_ids=['f1']),
                          call('finish', status='not_confirmed', summary='无观测', evidence_ids=[]))
        a = Agent(m, body)
        self.assertEqual((await a.run('拍摄'))['status'], 'not_confirmed')
        self.assertEqual(m.requests[1][0]['last_tool']['status'], 'rejected')
        self.assertEqual(m.requests[2][0]['last_tool']['reason'], 'missing or unknown evidence')

    async def test_pose_change_disables_motion_and_real_body_never_calls_model(self):
        body = FakeBody()

        def turn(_):
            body.current = replace(body.current, action_authorized=False, pose_valid=False,
                                   mode='failsafe', position_hold_confirmed=False)
            return call('look', yaw_delta_deg=20)

        m = ScriptedModel(turn, call('finish', status='not_confirmed', summary='无定位', evidence_ids=[]))
        r = await Agent(m, body).run('转向')
        self.assertEqual(r['status'], 'not_confirmed')
        self.assertEqual(r['body']['mode'], 'failsafe')
        self.assertEqual(body.turns, [])
        body.current = replace(body.current, simulation=False)
        m = ScriptedModel()
        r = await Agent(m, body).run('查看')
        self.assertEqual(r['reason'], 'not_simulation')
        self.assertEqual(m.requests, [])

    async def test_ask_user_then_resume_same_task(self):
        m = ScriptedModel(call('ask_user', question='哪一个货架？'), call('get_state'),
                          call('finish', status='completed', summary='已读取状态', evidence_ids=['c2']))
        a = Agent(m, FakeBody())
        waiting = await a.run('查看它')
        self.assertEqual(waiting['status'], 'waiting')
        result = await a.resume(waiting['task_id'], '先读自身状态')
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['task_id'], waiting['task_id'])
        self.assertEqual(m.requests[1][0]['user_answers'], ['先读自身状态'])
