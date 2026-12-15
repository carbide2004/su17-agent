import asyncio
from dataclasses import replace
from io import StringIO
import json
import threading
import unittest

from su17_agent.__main__ import interact
from su17_agent.observation import Frame
from su17_agent.qwen import BadReply, QwenError
from su17_agent.runtime import ActionReceipt, Agent, BodyState, Limits
from su17_agent.tools import move_target


def call(name, **arguments):
    return dict(text='想法', call=dict(name=name, arguments=arguments))


def speech(text):
    return dict(text=text, call=None)


class ScriptedModel:
    def __init__(self, *steps):
        self.steps = iter(steps)
        self.requests = []

    def decide(self, messages, *, tools, timeout):
        self.requests.append((messages, {tool['function']['name'] for tool in tools}))
        step = next(self.steps)
        return step() if callable(step) else step

    def said(self, i):
        """Everything the model was shown in request i."""
        return '\n'.join(m['text'] for m in self.requests[i][0])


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
        return Frame(f'{self.frames:032x}', stamp, pose_epoch,
                     16, 16, b'\xff\xd8\xff\xd9', (2.,)*256, 16., 16., 7.5, 7.5, camera_to_local)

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

    async def move(self, *, action_id, front_m):
        old = self.current
        target = move_target(old.position_m, old.heading_deg, front_m)
        self.current = replace(old, position_m=target, stamp_ns=old.stamp_ns+10)
        return ActionReceipt(action_id, self.current.stamp_ns, old.heading_deg, True, target, old.pose_epoch,
                             'move-request', 'move', old.position_m, target, old.heading_deg, old.heading_deg)

    async def climb(self, *, action_id, up_m):
        old = self.current
        n, e, d = old.position_m
        self.current = replace(old, position_m=(n, e, d - up_m), stamp_ns=old.stamp_ns+10)
        s = self.current
        return ActionReceipt(action_id, s.stamp_ns, s.heading_deg, True, s.position_m, s.pose_epoch, 'climb-request',
                             'climb', old.position_m, s.position_m, s.heading_deg, s.heading_deg)

    async def stop(self):
        self.stops += 1
        if self.on_stop:
            await self.on_stop()
        self.current = replace(self.current, stamp_ns=self.current.stamp_ns+10)
        s = self.current
        return ActionReceipt('stop', s.stamp_ns, s.heading_deg, not self.force_bad_stop,
                             s.position_m, s.pose_epoch, 'stop-request', 'stop')


class TestAgent(unittest.IsolatedAsyncioTestCase):
    async def test_conversation_keeps_images_thoughts_and_results_across_turns(self):
        m = ScriptedModel(call('look'), call('turn', yaw_delta_deg=-30), speech('f1 里有东西吗？'),
                          call('range', frame_id='f1', roi=[.1, .1, .9, .9]),
                          call('range', frame_id='f2', roi=[.1, .1, .9, .9]), speech('量到了。'))
        body, report = FakeBody(), StringIO()
        agent = Agent(m, body, audit=report)
        first = await agent.run('拍一张', input_source='proxy')
        self.assertEqual((first['status'], first['summary']), ('spoken', 'f1 里有东西吗？'))
        self.assertEqual(m.requests[0][0][0]['text'].splitlines()[0], '拍一张')
        # A completed motion brings its own new photo, taken after the confirmed receipt.
        self.assertEqual([x.get('frame_id') for x in m.requests[2][0] if 'image' in x], ['f1', 'f2'])
        self.assertEqual(body.capture_after[1], agent.last_action[1].finished_ns)
        self.assertIn('想法', m.said(2))
        second = await agent.run('量一下')
        self.assertEqual(second['session_id'], first['session_id'])
        roles = [x['role'] for x in m.requests[-1][0]]
        self.assertEqual(roles, ['user', 'assistant', 'tool', 'assistant', 'tool', 'assistant',
                                 'user', 'assistant', 'tool', 'assistant', 'tool'])
        self.assertIn('拍一张', m.said(4))
        self.assertIn('量一下', m.said(4))
        self.assertNotIn('range_m', m.said(4))  # An old frame is another viewpoint.
        self.assertIn('range_m', m.said(5))
        events = [json.loads(line) for line in report.getvalue().splitlines()]
        self.assertEqual([e['seq'] for e in events], list(range(1, len(events)+1)))
        self.assertEqual(events[0]['input_source'], 'proxy')
        self.assertNotIn('forward', m.requests[0][1])

    async def test_forward_moves_when_permitted(self):
        body = FakeBody()
        body.current = replace(body.current, translation_authorized=True)
        m = ScriptedModel(call('forward', distance_m=.3), speech('到了。'))
        result = await Agent(m, body, motion_allowed=True).run('往前')
        self.assertEqual(result['status'], 'spoken')
        self.assertEqual(body.current.position_m, (.3, 0., 1.))

    async def test_climb_reports_measured_height_change(self):
        for up in (.3, -.3):
            with self.subTest(up=up):
                body = FakeBody()
                body.current = replace(body.current, translation_authorized=True)
                m = ScriptedModel(call('climb', up_m=up), speech('到了。'))
                self.assertEqual((await Agent(m, body, motion_allowed=True).run('升降'))['status'], 'spoken')
                self.assertIn(f'"actual_up_m":{up}', m.said(1))
                self.assertEqual(body.frames, 1)

    async def test_early_stop_reports_measured_distance_reason_and_a_new_photo(self):
        for commanded, status in ((True, 'stopped_early'), (False, 'rejected')):
            with self.subTest(commanded=commanded):
                body = FakeBody()
                body.current = replace(body.current, translation_authorized=True)
                reached = .25 if commanded else 0.

                async def move(*, action_id, front_m):
                    old = body.current
                    end = move_target(old.position_m, old.heading_deg, reached)
                    target = move_target(old.position_m, old.heading_deg, front_m)
                    body.current = replace(old, position_m=end, stamp_ns=old.stamp_ns+10)
                    return ActionReceipt(action_id, body.current.stamp_ns, old.heading_deg, True, end, old.pose_epoch,
                                         'move-request', 'move', old.position_m, target, old.heading_deg,
                                         old.heading_deg, stopped_reason='near return', commanded=commanded,
                                         depth_check=dict(nearest_m=.6))

                body.move, report = move, StringIO()
                m = ScriptedModel(call('forward', distance_m=.5), speech('停了。'))
                result = await Agent(m, body, motion_allowed=True, audit=report).run('往前')
                self.assertEqual(result['status'], 'spoken')
                self.assertEqual(body.stops, 0)
                self.assertIn(f'"status":"{status}"', m.said(1))
                self.assertIn('near return', m.said(1))
                self.assertIn(f'"actual_forward_m":{reached}', m.said(1))
                self.assertEqual(body.frames, int(commanded))
                self.assertIn('nearest_m', report.getvalue())

    async def test_blocked_forward_brings_a_photo_with_the_obstacle_marked(self):
        # FakeBody's camera looks along local +X from (0, 0, 1) with a 16 px image and fx 16.
        for box, roi in (([[2., -.5, .5], [2.2, .5, 1.5]], [.25, .25, .75, .75]), ([[-3., 0., 0.], [-2., 1., 1.]], None)):
            with self.subTest(box=box):
                body = FakeBody()
                body.current = replace(body.current, translation_authorized=True)

                async def move(*, action_id, front_m):
                    old = body.current
                    target = move_target(old.position_m, old.heading_deg, front_m)
                    body.current = replace(old, stamp_ns=old.stamp_ns+10)
                    return ActionReceipt(action_id, body.current.stamp_ns, old.heading_deg, True, old.position_m,
                                         old.pose_epoch, 'move-request', 'move', old.position_m, target,
                                         old.heading_deg, old.heading_deg, stopped_reason='mapped obstacle',
                                         commanded=False, depth_check=dict(nearest_m=.6, obstacle_box_m=box))

                body.move = move
                m = ScriptedModel(call('forward', distance_m=.5), speech('被拦了。'))
                await Agent(m, body, motion_allowed=True).run('往前')
                self.assertEqual(body.frames, 1)
                self.assertIn('"status":"rejected"', m.said(1))
                self.assertIn('"frame_id":"f1"', m.said(1))
                self.assertIn(f'"obstacle_roi":{json.dumps(roi, separators=(",", ":"))}', m.said(1))

    async def test_invalid_reply_is_explained_and_retried_but_not_forever(self):
        def truncated():
            raise BadReply('回复太长被截断')

        body = FakeBody()
        m = ScriptedModel(truncated, call('turn', yaw_delta_deg=190), speech('好。'),
                          truncated, truncated, truncated, speech('又好了。'))
        agent = Agent(m, body)
        self.assertEqual((await agent.run('看看'))['status'], 'spoken')
        self.assertIn('被截断', m.said(1))
        self.assertIn('invalid argument', m.said(2))
        self.assertEqual(body.turns, [])
        self.assertEqual((await agent.run('再看'))['reason'], 'model_error')
        self.assertEqual((await agent.run('继续'))['summary'], '又好了。')
        self.assertIn('本轮未完成', m.said(6))

    async def test_last_request_can_only_speak(self):
        m = ScriptedModel(call('look'), speech('只拍了一张。'))
        result = await Agent(m, FakeBody(), Limits(model_calls=2)).run('找东西')
        self.assertEqual(result['status'], 'spoken')
        self.assertEqual(m.requests[1][1], set())

    async def test_cancelled_model_reply_cannot_act_during_replacement_turn(self):
        started, released = asyncio.Event(), threading.Event()
        loop = asyncio.get_running_loop()

        def delayed():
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
        m = ScriptedModel(call('turn', yaw_delta_deg=20), call('look'), speech('停止后拍摄。'))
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
        stop_finished = r['stop']['receipt']['finished_ns']
        self.assertEqual((await a.run('停止后拍一张'))['status'], 'spoken')
        self.assertEqual(body.capture_after, [stop_finished])
        self.assertIn('"after_action_id":"a2"', m.said(-1))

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
        self.assertEqual(a.last_action[1].operation, 'stop')

    async def test_model_error_preserves_session_and_failed_stop_disables_motion(self):
        def unavailable():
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
        self.assertIn('上次停止未确认。', m.said(1))
        self.assertIn('hover', m.requests[1][1])

    async def test_timeout_and_unverified_motion_are_not_success(self):
        def delayed():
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

    async def test_failed_recapture_cannot_leave_a_live_range_after_turn(self):
        body = FakeBody()

        async def stale():
            body.old_frame = True

        body.on_turn = stale
        model = ScriptedModel(call('look'), call('turn', yaw_delta_deg=90),
                              call('range', frame_id='f1', roi=[.1, .1, .9, .9]), speech('done'))
        agent = Agent(model, body)
        await agent.run('inspect')
        self.assertIn('请先 look', model.said(3))
        self.assertNotIn('range_m', model.said(3))
        self.assertFalse(agent.memory.landmarks)

    async def test_wrong_frame_time_is_rejected(self):
        body = FakeBody()
        body.old_frame = True
        m = ScriptedModel(call('look'), speech('未取得观测'))
        self.assertEqual((await Agent(m, body).run('拍摄'))['summary'], '未取得观测')
        self.assertIn('stale', m.said(1))

    async def test_pose_change_rechecks_motion_authorization(self):
        body = FakeBody()

        def revoke():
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

    async def test_report_streams_progress_without_ending_turn_and_blocks_consecutive_reports(self):
        output, audit = StringIO(), StringIO()
        m = ScriptedModel(
            call('report', text='第三层有橙色大桶和灰色托盘。'),
            call('turn', yaw_delta_deg=90),
            speech('右转看完了，过道有叉车。'),
        )
        body = FakeBody()
        a = Agent(m, body, motion_allowed=True, audit=audit)
        await interact(a, StringIO('先说第三层有什么，再右转看看过道\n'), output, input_source='proxy')
        replies = [json.loads(row) for row in output.getvalue().splitlines()]
        self.assertEqual([r['status'] for r in replies], ['progress', 'spoken'])
        self.assertEqual(replies[0]['summary'], '第三层有橙色大桶和灰色托盘。')
        self.assertEqual(replies[1]['summary'], '右转看完了，过道有叉车。')
        self.assertEqual(replies[0]['task_id'], replies[1]['task_id'])
        self.assertEqual(len(body.turns), 1)
        # Immediately after report, report is temporarily disabled so the model cannot loop on it.
        self.assertIn('report', m.requests[0][1])
        self.assertNotIn('report', m.requests[1][1])
        self.assertIn('report', m.requests[2][1])
        events = [json.loads(row) for row in audit.getvalue().splitlines()]
        reported = [e for e in events if e['event'] == 'progress_reported']
        self.assertEqual(len(reported), 1)
        self.assertEqual(reported[0]['text'], '第三层有橙色大桶和灰色托盘。')

    async def test_duplicate_zoom_in_active_window_is_rejected(self):
        from io import BytesIO
        from PIL import Image

        buf = BytesIO()
        Image.new('RGB', (64, 64), (120, 80, 40)).save(buf, format='JPEG')
        real_jpeg = buf.getvalue()

        class RealImageBody(FakeBody):
            async def observe(self, *, after_ns, pose_epoch):
                frame = await super().observe(after_ns=after_ns, pose_epoch=pose_epoch)
                return replace(frame, width=64, height=64, image_jpeg=real_jpeg, depth_m=(2.,) * (64 * 64))

        audit = StringIO()
        m = ScriptedModel(
            call('look'),
            call('zoom', frame_id='f1', roi=[.1, .1, .5, .5]),
            call('zoom', frame_id='f1', roi=[.1, .1, .5, .5]),
            call('zoom', frame_id='f1', roi=[.115, .1, .5, .5]),
            call('zoom', frame_id='f1', roi=[.2, .2, .4, .4]),
            call('zoom', frame_id='f1', roi=[.5, .1, .9, .5]),
            speech('字太小看不清。'),
        )
        result = await Agent(m, RealImageBody(), audit=audit).run('放大看看')
        self.assertEqual(result['status'], 'spoken')
        zoom_results = [json.loads(row)['result'] for row in audit.getvalue().splitlines()
                        if json.loads(row).get('event') == 'tool_result' and json.loads(row).get('tool') == 'zoom']
        self.assertEqual([r['status'] for r in zoom_results],
                         ['succeeded', 'rejected', 'rejected', 'succeeded', 'succeeded'])
        self.assertIn('重复 zoom', zoom_results[1]['reason'])

    async def test_not_settled_is_distinguished_from_obstacle_blocked_and_tracks_cumulative_motion(self):
        body = FakeBody()
        body.current = replace(body.current, translation_authorized=True)
        step = {'n': 0}

        async def move(*, action_id, front_m):
            step['n'] += 1
            old = body.current
            end = move_target(old.position_m, old.heading_deg, front_m)
            body.current = replace(old, position_m=end, stamp_ns=old.stamp_ns + 10)
            if step['n'] == 1:
                return ActionReceipt(action_id, body.current.stamp_ns, old.heading_deg, True, end, old.pose_epoch,
                                     'move-1', 'move', old.position_m, end, old.heading_deg, old.heading_deg,
                                     stopped_reason='target did not settle', commanded=True)
            return ActionReceipt(action_id, body.current.stamp_ns, old.heading_deg, True, end, old.pose_epoch,
                                 'move-2', 'move', old.position_m, end, old.heading_deg, old.heading_deg)

        body.move = move
        m = ScriptedModel(
            call('forward', distance_m=.5),
            call('forward', distance_m=.5),
            call('climb', up_m=.4),
            speech('累计前进了 1 米、升高 0.4 米。'),
        )
        res = await Agent(m, body, motion_allowed=True).run('前进 1 米再升高 0.4 米')
        self.assertEqual(res['status'], 'spoken')
        # First move did not settle -> explicitly status=not_settled & stop_kind=not_settled (NOT obstacle_blocked)
        self.assertIn('"status":"not_settled"', m.said(1))
        self.assertIn('"stop_kind":"not_settled"', m.said(1))
        self.assertIn('"turn_forward_m":0.5', m.said(1))
        # Second move accumulates to 1.0 m automatically and reports turn_moved in status
        self.assertIn('"turn_forward_m":1.0', m.said(2))
        self.assertIn('"forward_m":1.0', m.said(2))
        # Climb accumulates up_m=0.4
        self.assertIn('"turn_up_m":0.4', m.said(3))
        self.assertIn('"net_up_m":0.4', m.said(3))
