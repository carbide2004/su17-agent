import asyncio
from dataclasses import replace
from io import StringIO
import json
import threading
import unittest

from su17_agent.__main__ import interact
from su17_agent.observation import Frame, FrameHeading
from su17_agent.qwen import QwenError
from su17_agent.runtime import ActionReceipt, Agent, BodyState, Limits
from su17_agent.tools import move_target


def call(name, **arguments):
    return dict(name=name, arguments=arguments)


def speech(text, *evidence):
    return call('speak', text=text, evidence_ids=list(evidence))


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
        self.stops = 0
        self.frames = 0
        self.capture_after = []
        self.force_bad_receipt = False
        self.force_bad_stop = False
        self.old_frame = False
        self.include_frame_heading = True
        self.heading_receipt_offset_ns = 0
        self.frame_cx = 7.5
        self.camera_yaw_offset_deg = 0.
        self.on_turn = None
        self.on_stop = None

    async def state(self):
        return self.current

    async def observe(self, *, after_ns, pose_epoch):
        self.frames += 1
        self.capture_after.append(after_ns)
        self.current = replace(self.current, stamp_ns=after_ns+2)
        camera_to_local = ((0., 0., 1., 0.), (-1., 0., 0., 0.),
                           (0., -1., 0., 1.), (0., 0., 0., 1.))
        stamp = after_ns+1 if not self.old_frame else after_ns
        yaw = (self.current.heading_deg + 180.) % 360. - 180.
        heading = (FrameHeading(yaw, stamp + self.heading_receipt_offset_ns, self.camera_yaw_offset_deg)
                   if self.include_frame_heading else None)
        return Frame(f'{self.frames:032x}', stamp, pose_epoch,
                     16, 16, b'\xff\xd8\xff\xd9', (2.,)*256, 16., 16., self.frame_cx, 7.5, camera_to_local,
                     px4_heading=heading)

    async def turn(self, *, action_id, yaw_delta_deg):
        self.turns.append((action_id, yaw_delta_deg))
        old = self.current
        if self.on_turn:
            await self.on_turn()
        self.current = replace(old, heading_deg=old.heading_deg+yaw_delta_deg, stamp_ns=old.stamp_ns+10)
        s = self.current
        return ActionReceipt(action_id, s.stamp_ns, s.heading_deg, not self.force_bad_receipt,
                             s.position_m, s.pose_epoch, 'turn-request', 'turn', old.position_m,
                             s.position_m, old.heading_deg, s.heading_deg)

    async def move(self, *, action_id, front_m, right_m, up_m):
        old = self.current
        target = move_target(old.position_m, old.heading_deg, front_m, right_m, up_m)
        self.current = replace(old, position_m=target, stamp_ns=old.stamp_ns+10)
        return ActionReceipt(action_id, self.current.stamp_ns, old.heading_deg, True, target, old.pose_epoch,
                             'move-request', 'move', old.position_m, target, old.heading_deg, old.heading_deg)

    async def stop(self):
        self.stops += 1
        if self.on_stop:
            await self.on_stop()
        self.current = replace(self.current, stamp_ns=self.current.stamp_ns+10)
        s = self.current
        return ActionReceipt('stop', s.stamp_ns, s.heading_deg, not self.force_bad_stop,
                             s.position_m, s.pose_epoch, 'stop-request', 'stop')


class TestAgent(unittest.IsolatedAsyncioTestCase):
    async def test_speech_yields_and_next_turn_can_review_history(self):
        m = ScriptedModel(call('look'), call('range', frame_id='f1', roi=[.1, .1, .9, .9]),
                          speech('已拍摄并测距。', 'c2', 'f1'),
                          call('review', frame_id='f1'), speech('这是此前拍摄的图。', 'f1'))
        body, report = FakeBody(), StringIO()
        agent = Agent(m, body, audit=report)
        r = await agent.run('拍一张前方图并量距离', input_source='proxy')
        self.assertEqual(r['status'], 'spoken', agent.history())
        self.assertEqual(r['evidence_ids'], ['c2', 'f1'])
        self.assertEqual(m.requests[0][0]['memory'], {'observations': [], 'evidence': []})
        self.assertIsNone(m.requests[0][2])
        self.assertIsNotNone(m.requests[1][2])
        self.assertIsNone(m.requests[2][2])
        pair = m.requests[2][0]['tool_steps'][-1]
        self.assertIn('range_m', pair['tool_result'])
        self.assertEqual(pair['tool_call']['call_id'], pair['tool_result']['call_id'])
        self.assertNotIn('move', m.requests[0][1])
        first_events = [json.loads(line) for line in report.getvalue().splitlines()]
        self.assertEqual(first_events[0]['input_source'], 'proxy')
        self.assertEqual(first_events[-1]['result'], json.loads(json.dumps(r)))
        count = len(m.requests)
        self.assertEqual(count, 3)
        body.current = replace(body.current, pose_epoch='p2')
        r2 = await agent.run('回看刚才的图')
        self.assertEqual(r2['status'], 'spoken')
        self.assertEqual(r2['session_id'], r['session_id'])
        self.assertNotEqual(r2['task_id'], r['task_id'])
        self.assertEqual(m.requests[3][0]['conversation'][0]['assistant']['text'], r['summary'])
        old_step = m.requests[3][0]['tool_steps'][-1]
        self.assertTrue(old_step['historical'])
        self.assertEqual(old_step['tool_call']['call_id'], old_step['tool_result']['call_id'])
        self.assertTrue(m.requests[3][0]['memory']['observations'][0]['historical'])
        self.assertFalse(m.requests[3][0]['memory']['observations'][0]['current_epoch'])
        self.assertTrue(m.requests[4][0]['attachment_historical'])
        self.assertIsNotNone(m.requests[4][2])
        events = [json.loads(line) for line in report.getvalue().splitlines()]
        self.assertEqual([e['seq'] for e in events], list(range(1, len(events)+1)))

    async def test_image_note_keeps_source_without_becoming_evidence(self):
        m = ScriptedModel(call('look'), {**call('turn', yaw_delta_deg=45), 'observation': '边上有候选。'},
                          {**speech('还未核实。', 'f1'), 'observation': '无附件，丢弃。'}, speech('新任务。'))
        agent = Agent(m, FakeBody())
        result = await agent.run('找一个可见目标')
        self.assertEqual(result['evidence_ids'], ['f1'])
        context, _, image = m.requests[2]
        self.assertIsNone(image)
        self.assertEqual(context['earlier_image_notes'], [dict(frame_id='f1', crop=None,
                                                               historical=False, text='边上有候选。')])
        self.assertEqual(context['memory']['evidence'], ['f1', 'a2'])
        await agent.run('换个任务')
        self.assertNotIn('earlier_image_notes', m.requests[3][0])

    async def test_turn_then_capture_does_not_add_evidence_automatically(self):
        m = ScriptedModel(call('turn', yaw_delta_deg=-30), call('look', after_action_id='f1'),
                          call('look'), speech('已转向。', 'a1'))
        body = FakeBody()
        agent = Agent(m, body, motion_allowed=True)
        result = await agent.run('向左转，然后拍一张照片')
        self.assertEqual(result['status'], 'spoken', agent.history())
        self.assertEqual(body.turns, [('a1', -30)])
        self.assertEqual(result['evidence_ids'], ['a1'])
        action = m.requests[1][0]['tool_steps'][-1]['tool_result']
        rejection = m.requests[2][0]['tool_steps'][-1]['tool_result']
        self.assertEqual(rejection['status'], 'rejected')
        self.assertEqual(rejection['reason'], 'tool arguments contain unrecognized fields')
        frame = m.requests[3][0]['memory']['observations'][0]
        self.assertGreater(frame['stamp_ns'], action['finished_ns'])
        self.assertEqual(m.requests[3][0]['tool_steps'][-1]['tool_result']['after_action_id'], 'a1')

    async def test_heading_coverage_uses_captures_not_turn_receipts(self):
        body = FakeBody()
        body.current = replace(body.current, heading_deg=10.)
        m = ScriptedModel(call('look'), call('turn', yaw_delta_deg=30), call('look'),
                          call('review', frame_id='f1'), speech('已拍两张。', 'f1', 'f2'))
        result = await Agent(m, body).run('比较已观察方位')
        self.assertEqual(result['status'], 'spoken')
        empty, first, turned, second, reviewed = [c['heading_coverage']['current_turn'] for c, _, _ in m.requests]
        self.assertEqual(empty['observed_deg'], [])
        self.assertEqual(empty['unobserved_deg'], [[0., 360.]])
        self.assertEqual(first['observed_deg'], [[0., 36.57], [343.43, 360.]])
        self.assertEqual(first['unobserved_deg'], [[36.57, 343.43]])
        self.assertEqual(turned, first)
        self.assertIn('look', m.requests[2][1])
        self.assertEqual(second['observed_deg'], [[0., 66.57], [343.43, 360.]])
        self.assertEqual(reviewed, second)
        observations = m.requests[3][0]['memory']['observations']
        self.assertEqual([f['heading_deg'] for f in observations], [10., 40.])
        self.assertEqual(observations[0]['camera_hfov_deg'], 53.13)

    async def test_new_view_estimate_counts_photos_since_last_confirmed_move(self):
        body = FakeBody()
        body.current = replace(body.current, translation_authorized=True,
                               startup_box_m={'min': (-1., -1., 0.), 'max': (1., 1., 2.)})
        m = ScriptedModel(call('look'), call('turn', yaw_delta_deg=45), call('look'),
                          call('move', front_m=0, right_m=.25, up_m=0), speech('未检查新位置。'))
        result = await Agent(m, body, motion_allowed=True).run('换几个视角看看')
        self.assertEqual(result['status'], 'spoken')
        first, turned, photographed, moved = [c['current_viewpoint'] for c, _, _ in m.requests[1:]]
        self.assertEqual(first['look_adds_deg'], 0.)
        self.assertEqual(turned['unphotographed_deg'], first['unphotographed_deg'])
        self.assertEqual(turned['look_adds_deg'], 45.)
        self.assertEqual(photographed['after_turn_look_adds_deg'], [
            {'yaw_delta_deg': -45., 'adds_deg': 0.}, {'yaw_delta_deg': 45., 'adds_deg': 45.}])
        self.assertEqual(moved['unphotographed_deg'], [[0., 360.]])
        self.assertEqual(moved['look_adds_deg'], 53.1)

    async def test_heading_coverage_uses_both_image_edges_and_camera_mount_yaw(self):
        body = FakeBody()
        body.current = replace(body.current, heading_deg=75.)
        body.frame_cx = 3.5
        body.camera_yaw_offset_deg = 15.
        m = ScriptedModel(call('look'), speech('已拍。', 'f1'))
        result = await Agent(m, body).run('拍一张')
        self.assertEqual(result['evidence_ids'], ['f1'])
        coverage = m.requests[-1][0]['heading_coverage']['current_turn']
        self.assertEqual(coverage['observed_deg'], [[75.96, 126.87]])
        self.assertEqual(coverage['unobserved_deg'], [[0., 75.96], [126.87, 360.]])

    async def test_heading_coverage_keeps_history_separate_and_requires_a_current_epoch(self):
        body = FakeBody()
        m = ScriptedModel(call('look'), speech('图。', 'f1'), speech('无新图。'),
                          speech('当前定位不可用。'), speech('时钟回退。'), speech('新的定位参考系。'))
        agent = Agent(m, body)
        await agent.run('拍一张')
        await agent.run('查询方位')
        coverage = m.requests[2][0]['heading_coverage']
        self.assertEqual(coverage['pose_epoch'], 'p1')
        self.assertEqual(coverage['current_turn']['observed_deg'], [])
        self.assertTrue(coverage['historical_cached']['observed_deg'])
        valid_state = body.current
        body.current = replace(valid_state, pose_valid=False)
        await agent.run('定位失效后查询')
        self.assertIsNone(m.requests[3][0]['heading_coverage']['current_turn'])
        self.assertIsNone(m.requests[3][0]['heading_coverage']['historical_cached'])
        body.current = replace(valid_state, stamp_ns=10)
        await agent.run('时钟回退后查询')
        self.assertEqual(m.requests[4][0]['heading_coverage']['historical_cached']['observed_deg'], [])
        body.current = replace(valid_state, pose_epoch='p2')
        await agent.run('重新定位后查询')
        self.assertEqual(m.requests[5][0]['heading_coverage']['historical_cached']['observed_deg'], [])
        self.assertTrue(m.requests[5][0]['memory']['observations'][0]['historical'])

    async def test_heading_coverage_ignores_missing_and_pre_action_telemetry(self):
        body = FakeBody()
        body.include_frame_heading = False

        def turn(_):
            body.include_frame_heading = True
            body.heading_receipt_offset_ns = -2
            return call('turn', yaw_delta_deg=30)

        m = ScriptedModel(call('look'), turn, call('look'), speech('图。', 'f1', 'f2'))
        result = await Agent(m, body).run('拍摄，转向后再拍')
        self.assertEqual(result['evidence_ids'], ['f1', 'f2'])
        context = m.requests[-1][0]
        self.assertEqual(context['heading_coverage']['current_turn'], dict(
            observed_deg=[], unobserved_deg=[[0., 360.]], frames_without_heading=2))
        self.assertEqual([f['heading_deg'] for f in context['memory']['observations']], [None, None])
        self.assertNotIn('px4_heading', context['tool_steps'][-1]['tool_result']['frame'])

    async def test_full_rotation_and_fresh_views_have_only_a_total_budget(self):
        body = FakeBody()
        actions = [step for _ in range(8) for step in (call('turn', yaw_delta_deg=45), call('look'))]
        m = ScriptedModel(*actions, speech('查过八个方向。', 'f1', 'f8'))
        agent = Agent(m, body, Limits(model_calls=17))
        result = await agent.run('找一个目标')
        self.assertEqual(result['status'], 'spoken', agent.history())
        self.assertEqual(len(body.turns), 8)
        self.assertEqual(body.current.heading_deg, 360.)
        self.assertEqual(body.frames, 8)
        self.assertEqual(result['evidence_ids'], ['f1', 'f8'])
        self.assertEqual(m.requests[-1][0]['heading_coverage']['current_turn']['observed_deg'], [[0., 360.]])
        self.assertEqual(m.requests[-1][0]['heading_coverage']['current_turn']['unobserved_deg'], [])
        for i in range(8):
            context, enabled, _ = m.requests[2*i+1]
            self.assertIn('look', enabled)
            action = context['latest_confirmed_action']
            self.assertEqual(action['action_id'], f'a{2*i+1}')
            self.assertEqual(body.capture_after[i], action['finished_ns'])
        budgets = [context['budget'] for context, _, _ in m.requests]
        self.assertEqual([b['model_calls_left'] for b in budgets], list(range(17, 0, -1)))
        self.assertGreater(budgets[0]['seconds_left'], 0.)
        self.assertNotIn('hint', budgets[0])
        self.assertIn('hint', budgets[-3])
        self.assertTrue(budgets[-1]['speak_only'])
        self.assertEqual(m.requests[-1][1], set())

    async def test_look_across_turns_uses_confirmed_action_time_and_audits_real_frame_id(self):
        body = FakeBody()
        m = ScriptedModel(call('turn', yaw_delta_deg=20), speech('已转。', 'a1'),
                          call('look'), speech('图。', 'f1'), call('look'), speech('新图。', 'f2'))
        audit = StringIO()
        agent = Agent(m, body, audit=audit)
        await agent.run('转向')
        finished = body.current.stamp_ns
        # If a late body state has an older timestamp, the verified action still sets the lower bound.
        body.current = replace(body.current, stamp_ns=finished - 1)
        second = await agent.run('现在拍')
        self.assertEqual(second['evidence_ids'], ['f1'])
        self.assertEqual(body.capture_after, [finished])
        self.assertTrue(m.requests[2][0]['latest_confirmed_action']['historical'])
        result = m.requests[3][0]['tool_steps'][-1]['tool_result']
        self.assertEqual(result['after_action_id'], 'a1')
        self.assertEqual(result['frame']['frame_id'], 'f1')
        records = [json.loads(line) for line in audit.getvalue().splitlines()]
        saved = next(e for e in records if e['event'] == 'frame_saved')
        self.assertEqual((saved['call_id'], saved['evidence_id'], saved['frame_id']), ('c3', 'f1', f'{1:032x}'))
        self.assertNotIn(saved['frame_id'], json.dumps(m.requests[3][0]))
        body.current = replace(body.current, pose_epoch='p2', stamp_ns=10)
        third = await agent.run('在新的定位参考系拍')
        self.assertEqual(third['evidence_ids'], ['f2'])
        self.assertEqual(body.capture_after[-1], 10)
        self.assertNotIn('after_action_id', m.requests[-1][0]['tool_steps'][-1]['tool_result'])

    async def test_cancelled_model_reply_cannot_act_during_replacement_turn(self):
        started, released = asyncio.Event(), threading.Event()
        loop = asyncio.get_running_loop()

        def delayed(_):
            loop.call_soon_threadsafe(started.set)
            released.wait(2.)
            return call('turn', yaw_delta_deg=25)

        body = FakeBody()
        a = Agent(ScriptedModel(delayed, speech('不转向。')), body, motion_allowed=True)
        run = asyncio.create_task(a.run('向右转'))
        try:
            await asyncio.wait_for(started.wait(), 1.)
            stale_id = a.task_id
            self.assertTrue(await a.cancel(stale_id))
            self.assertEqual((await asyncio.wait_for(run, 1.))['status'], 'cancelled')
            replacement = asyncio.create_task(a.run('改口，不转向'))
            await asyncio.sleep(0)
            self.assertFalse(await a.cancel(stale_id))
            released.set()
            self.assertEqual((await asyncio.wait_for(replacement, 1.))['summary'], '不转向。')
            self.assertEqual(body.turns, [])
        finally:
            released.set()

    async def test_repeated_stop_interrupts_motion_and_waits_for_a_real_receipt(self):
        body = FakeBody()
        entered, interrupted, stopping, release_stop = (asyncio.Event() for _ in range(4))

        async def delay_turn():
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                interrupted.set()

        async def delay_stop():
            stopping.set()
            await release_stop.wait()

        body.on_turn, body.on_stop = delay_turn, delay_stop
        m = ScriptedModel(call('turn', yaw_delta_deg=20), call('look'), speech('停止后拍摄。', 'f1'))
        a = Agent(m, body, motion_allowed=True)
        run = asyncio.create_task(a.run('转一点'))
        await asyncio.wait_for(entered.wait(), 1.)
        first = asyncio.create_task(a.stop())
        await asyncio.wait_for(stopping.wait(), 1.)
        second = asyncio.create_task(a.stop())
        await asyncio.sleep(0)
        self.assertFalse(first.done())
        self.assertFalse(second.done())
        release_stop.set()
        r = await asyncio.wait_for(run, 1.)
        self.assertEqual(r['status'], 'cancelled')
        self.assertTrue(r['stop']['verified'])
        self.assertEqual(await first, await second)
        self.assertEqual(body.stops, 1)
        self.assertTrue(interrupted.is_set())
        self.assertEqual((r['stop']['call_id'], r['stop']['action_id']), ('c2', 'a2'))
        history = a.history()
        requested = next(e for e in history if e['event'] == 'stop_requested')
        stopped = next(e for e in history if e['event'] == 'stop_result')
        self.assertEqual(requested['call_id'], stopped['result']['call_id'])
        self.assertEqual(stopped['result']['action_id'], 'a2')
        stop_finished = r['stop']['receipt']['finished_ns']
        self.assertEqual((await a.run('停止后拍一张'))['evidence_ids'], ['f1'])
        self.assertEqual(body.capture_after, [stop_finished])
        self.assertEqual(m.requests[-1][0]['tool_steps'][-1]['tool_result']['after_action_id'], 'a2')

    async def test_repeated_caller_cancellation_does_not_cancel_stop(self):
        body = FakeBody()
        entered, stopping, release_stop = (asyncio.Event() for _ in range(3))

        async def delay_turn():
            entered.set()
            await asyncio.Event().wait()

        async def delay_stop():
            stopping.set()
            await release_stop.wait()

        body.on_turn, body.on_stop = delay_turn, delay_stop
        a = Agent(ScriptedModel(call('turn', yaw_delta_deg=20)), body, motion_allowed=True)
        run = asyncio.create_task(a.run('转一点'))
        await asyncio.wait_for(entered.wait(), 1.)
        run.cancel()
        await asyncio.wait_for(stopping.wait(), 1.)
        run.cancel()
        await asyncio.sleep(0)
        self.assertFalse(run.done())
        release_stop.set()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(run, 1.)
        self.assertEqual(body.stops, 1)
        self.assertTrue(a.history()[-1]['result']['stop']['verified'])

    async def test_model_error_preserves_session_and_failed_stop_disables_motion(self):
        def unavailable(_):
            raise QwenError('Qwen endpoint returned HTTP 503')

        body, report = FakeBody(), StringIO()
        body.force_bad_stop = True
        m = ScriptedModel(unavailable, call('turn', yaw_delta_deg=10), speech('继续对话。'))
        a = Agent(m, body, motion_allowed=True, audit=report)
        first = await a.run('还在吗？')
        self.assertEqual(first['reason'], 'model_error')
        self.assertIn('Qwen endpoint returned HTTP 503', report.getvalue())
        stopped = await a.stop()
        self.assertEqual(stopped['reason'], 'stop_unverified')
        second = await a.run('继续')
        self.assertEqual(second['status'], 'spoken')
        self.assertEqual(first['session_id'], second['session_id'])
        self.assertEqual(body.turns, [])
        self.assertNotIn('turn', m.requests[1][1])
        self.assertEqual(m.requests[1][0]['unavailable_tools']['turn'], '上次停止未确认。')
        self.assertIn('stop', m.requests[1][1])

    async def test_timeout_and_unverified_motion_are_not_success(self):
        def delayed(_):
            released.wait(.5)
            return call('turn', yaw_delta_deg=-20)

        released = threading.Event()
        body = FakeBody()
        try:
            r = await Agent(ScriptedModel(delayed), body, Limits(model_seconds=.05)).run('看看')
            self.assertEqual(r['reason'], 'model_timeout')
            self.assertEqual(body.turns, [])
        finally:
            released.set()
        body.force_bad_receipt = True
        model = ScriptedModel(call('turn', yaw_delta_deg=-20))
        r = await Agent(model, body, motion_allowed=True).run('转一下')
        self.assertEqual(r['reason'], 'motion_unverified')
        self.assertEqual(body.stops, 1)

    async def test_wrong_frame_time_and_forged_evidence_are_rejected(self):
        body = FakeBody()
        body.old_frame = True
        m = ScriptedModel(call('look'), speech('成功', 'f1'), speech('未取得观测'))
        a = Agent(m, body)
        self.assertEqual((await a.run('拍摄'))['summary'], '未取得观测')
        self.assertEqual(m.requests[1][0]['tool_steps'][-1]['tool_result']['status'], 'rejected')
        self.assertEqual(m.requests[2][0]['tool_steps'][-1]['tool_result']['reason'], 'unknown evidence')

    async def test_pose_change_rechecks_motion_authorization(self):
        body = FakeBody()

        def revoke(_):
            body.current = replace(body.current, action_authorized=False, pose_valid=False,
                                   mode='failsafe', position_hold_confirmed=False)
            return call('turn', yaw_delta_deg=20)

        m = ScriptedModel(revoke, speech('无定位'))
        r = await Agent(m, body, motion_allowed=True).run('转向')
        self.assertEqual(r['status'], 'spoken')
        self.assertEqual(r['body']['mode'], 'failsafe')
        self.assertEqual(body.turns, [])

    async def test_cli_pipe_processes_each_turn_and_marks_proxy(self):
        output, audit = StringIO(), StringIO()
        a = Agent(ScriptedModel(speech('哪个位置？'), speech('收到。')), FakeBody(), audit=audit)
        await interact(a, StringIO('查看它\n左边\n'), output, input_source='proxy')
        replies = [json.loads(row) for row in output.getvalue().splitlines()]
        self.assertEqual([r['summary'] for r in replies], ['哪个位置？', '收到。'])
        self.assertEqual(replies[0]['session_id'], replies[1]['session_id'])
        events = [json.loads(row) for row in audit.getvalue().splitlines()]
        self.assertEqual([e['input_source'] for e in events if e['event'] == 'task_started'], ['proxy', 'proxy'])
