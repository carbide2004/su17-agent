import asyncio
from dataclasses import replace
import json
import unittest

from su17_agent.memory import (MAX_HISTORY_CHARS, MAX_LOGGED_FRAMES, MAX_OBSERVATIONS,
                               SpatialMemory, compass_label, relative_label)
from su17_agent.qwen import MAX_IMAGES, QwenClient, fit
from su17_agent.runtime import Agent
from su17_agent.tools import schemas
from tests.test_qwen import CONTEXT, JPEG, LOOK, WireSocket, http_response
from tests.test_runtime import FakeBody, ScriptedModel, call, speech


class SpatialMemoryTests(unittest.TestCase):
    def test_history_preserves_source_frame_when_same_sector_changes(self):
        mem = SpatialMemory()
        for ref, label in (('f1', 'S-01桶区'), ('f2', 'W-01桶区')):
            mem.record_capture(ref, 0.)
            mem.record_seen([label], ref)
        scan = mem.scan_summary(0., history_query='检查S-01')
        self.assertEqual(scan['views'], ['f2[北0°,正前]:W-01桶区'])
        self.assertEqual(scan['history'], [dict(frame_id='f1', seen=['S-01桶区'])])

    def test_history_skips_empty_and_redundant_observations(self):
        mem = SpatialMemory()
        for ref, notes in (('f1', ['S-01']), ('f2', ['S-01']),
                           ('f3', ['W-01']), ('f4', [])):
            mem.record_capture(ref, 0.)
            mem.record_seen(notes, ref)
        scan = mem.scan_summary(0., history_query='对照S-01和W-01')
        self.assertEqual(scan['views'], ['f4[北0°,正前]'])
        self.assertEqual([row['frame_id'] for row in scan['history']], ['f3', 'f2'])
        mem.record_seen(['W-01', 'S-01'], 'f4')
        self.assertNotIn('history', mem.scan_summary(0., history_query='对照S-01和W-01'))

    def test_history_is_bounded_and_marks_missing_images(self):
        mem = SpatialMemory()
        for i in range(7):
            mem.record_capture(f'f{i}', 0.)
            mem.record_seen([f'货架{i}'])
        scan = mem.scan_summary(0., available_frame_ids={'f5', 'f6'}, history_query='检查货架')
        self.assertEqual([row['frame_id'] for row in scan['history']], ['f5', 'f4', 'f3'])
        self.assertEqual([row['image_available'] for row in scan['history']], [True, False, False])

    def test_runtime_exposes_history_and_actual_image_availability(self):
        async def run():
            model = ScriptedModel(
                call('look'),
                dict(call('look'), seen=['S-01桶区']),
                dict(call('report', text='已看到两个货区'), seen=['W-01桶区']),
                speech('请指定货区。'),
                speech('找到历史原图。'),
                speech('旧图需要重拍。'),
            )
            agent = Agent(model, FakeBody())
            await agent.run('看看货区')
            last_scan = lambda i: json.loads(model.requests[i][0][-1]['text'].rsplit('[状态] ', 1)[1])['scan']
            self.assertNotIn('history', last_scan(3))
            await agent.run('检查S-01')
            self.assertEqual(last_scan(4)['history'],
                             [dict(frame_id='f1', seen=['S-01桶区'], image_available=True,
                                   capture_call_id='c1', seen_call_ids={'S-01桶区': 'c2'})])
            del agent.frames['f1']
            await agent.run('检查S-01')
            self.assertEqual(last_scan(5)['history'],
                             [dict(frame_id='f1', seen=['S-01桶区'], image_available=False,
                                   capture_call_id='c1', seen_call_ids={'S-01桶区': 'c2'})])
        asyncio.run(run())

    def test_history_does_not_add_context_for_empty_or_unrelated_queries(self):
        mem = SpatialMemory()
        mem.record_capture('f1', 0.)
        mem.record_seen(['黄色警示牌'])
        mem.record_capture('f2', 0.)
        for query in ('', '   ', '降落', '检查S-01'):
            with self.subTest(query=query):
                self.assertEqual(mem.scan_summary(0., history_query=query), mem.scan_summary(0.))

    def test_history_filters_before_limiting_and_matches_identifiers_exactly(self):
        mem = SpatialMemory()
        for i, label in enumerate(('S-01桶区', 'S-010桶区', 'W-01桶区', 'E-01桶区', 'N-01桶区')):
            mem.record_capture(f'f{i}', 0.)
            mem.record_seen([label])
        scan = mem.scan_summary(0., history_query='复核s-01桶区')
        self.assertEqual(scan['history'], [dict(frame_id='f0', seen=['S-01桶区'])])
        self.assertNotIn('history', mem.scan_summary(0., history_query='检查S-02桶区'))

    def test_history_returns_only_matching_notes_and_no_historical_distance(self):
        mem = SpatialMemory()
        mem.record_capture('f1', 0.)
        mem.record_seen(['黄色警示牌', '红色叉车'])
        mem.record_range('f1', 5.14)
        mem.record_capture('f2', 0.)
        self.assertEqual(mem.scan_summary(0., history_query='回看警示牌')['history'],
                         [dict(frame_id='f1', seen=['黄色警示牌'])])

    def test_history_does_not_confuse_objects_with_the_same_color(self):
        mem = SpatialMemory()
        mem.record_capture('f1', 0.)
        mem.record_seen(['黄色叉车', '黄色警示牌'])
        mem.record_capture('f2', 0.)
        self.assertEqual(mem.scan_summary(0., history_query='检查黄色警示牌')['history'],
                         [dict(frame_id='f1', seen=['黄色警示牌'])])
        self.assertEqual(mem.scan_summary(0., history_query='检查叉车')['history'],
                         [dict(frame_id='f1', seen=['黄色叉车'])])

    def test_runtime_history_can_be_disabled_for_comparison(self):
        async def run():
            model = ScriptedModel(speech('完成。'))
            agent = Agent(model, FakeBody(), memory_history=False)
            agent.memory.record_capture('f1', 0.)
            agent.memory.record_seen(['S-01桶区'])
            agent.memory.record_capture('f2', 0.)
            await agent.run('检查S-01')
            scan = json.loads(model.requests[0][0][-1]['text'].rsplit('[状态] ', 1)[1])['scan']
            self.assertNotIn('history', scan)
            self.assertEqual(scan, agent.memory.scan_summary(0.))
        asyncio.run(run())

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
        scan = mem.scan_summary(current_heading_deg=330.0)
        self.assertIn('东北', scan['uncovered'])
        self.assertIn('东南', scan['uncovered'])
        self.assertIn('西', scan['uncovered'])

        # 60-degree scan fills all 8 compass octants.
        for idx, deg in enumerate((0.0, 60.0, 120.0, 180.0, 240.0, 300.0), start=4):
            mem.record_capture(f'f{idx}', deg)
        scan_full = mem.scan_summary(current_heading_deg=300.0)
        self.assertEqual(scan_full['covered'], '8/8')
        self.assertNotIn('uncovered', scan_full)

    def test_seen_ledger_global_to_ego_and_3d_range_projection(self):
        mem = SpatialMemory()
        mem.record_capture('f1', 90.0, (0.0, 0.0, -1.85))
        mem.record_seen(['黄色叉车', '货架A', '黄色叉车'])
        # Record exact 3D point 7 m East of origin (NED: N=0, E=7, D=-1.85).
        mem.record_range('f1', 7.0, bearing_deg=0.0, point_local_m=[0.0, 7.0, -1.85])
        mem.record_capture('f2', 180.0, (0.0, 0.0, -1.85))
        mem.record_seen(['橙色桶'])
        # External detector plug-in hook writes cleanly into the same landmark table.
        mem.record_landmark('灭火器', 'f2', 165.0, range_m=4.2, source='detector')

        # Standing at (0, 2, -1.85) facing South (180 deg):
        # f1's 3D point at (0, 7, -1.85) is now 5.0 m away at East (90 deg) -> 左转90°!
        scan = mem.scan_summary(current_heading_deg=180.0, current_position_m=(0.0, 2.0, -1.85))
        joined = ' | '.join(scan['views'])
        self.assertIn('f1[东90°,左转90°]:黄色叉车/货架A', joined)
        self.assertIn('f2[南180°,正前]:橙色桶', joined)
        self.assertEqual(scan['points'][0]['distance_m'], 5.)
        self.assertEqual(scan['points'][0]['turn'], '左转90°')
        self.assertEqual(scan['points'][1]['label'], '灭火器')
        self.assertEqual(scan['points'][1]['original_range_m'], 4.2)

    def test_two_anonymous_rois_do_not_inherit_first_seen_object(self):
        mem = SpatialMemory()
        mem.record_capture('f1', 0.)
        mem.record_seen(['推车', '圆桶'])
        for x in (.1, .6):
            mem.record_range('f1', 2 + x, roi=[x, .2, x + .1, .3])
        points = mem.scan_summary(0.)['points']
        self.assertEqual([p['roi'][0] for p in points], [.1, .6])
        self.assertEqual({p['label'] for p in points}, {'匿名测距点'})

    def test_keyframe_preserving_fit_protects_panoramic_snapshots_from_zoom_flood(self):
        messages = [dict(role='user', text='任务', instruction=True)]
        # 4 distinct panoramic keyframes (东, 南, 西, 北) + 4 zoom crops on 北.
        for idx, bucket in enumerate(('东', '南', '西', '北'), start=1):
            messages += [
                dict(role='assistant', text='看', call=dict(LOOK, id=f'c{idx}')),
                dict(role='tool', call_id=f'c{idx}', text='ok', image=JPEG,
                     frame_id=f'f{idx}', image_kind='keyframe', heading_bucket=bucket),
            ]
        for z in range(1, 5):
            messages += [
                dict(role='assistant', text='放大', call=dict(name='zoom', arguments={}, id=f'z{z}')),
                dict(role='tool', call_id=f'z{z}', text='crop', image=JPEG,
                     frame_id=f'z{z}', image_kind='zoom'),
            ]
        kept = fit(messages, 100_000)
        kept_ids = [m['frame_id'] for m in kept if 'image' in m]
        self.assertEqual(len(kept_ids), MAX_IMAGES)
        # All 4 distinct panoramic keyframes survive alongside the 2 newest zoom crops!
        for fid in ('f1', 'f2', 'f3', 'f4', 'z3', 'z4'):
            self.assertIn(fid, kept_ids)
        self.assertNotIn('z1', kept_ids)
        self.assertNotIn('z2', kept_ids)

    def test_panorama_keeps_source_frame_across_cache_eviction(self):
        agent = Agent(ScriptedModel(), FakeBody())
        agent.messages.append(dict(role='user', instruction=True, text='scan'))
        for i in range(16):
            ref = f'f{i}'
            agent.frames[ref] = object()
            agent.messages.append(dict(role='tool', text=ref, image=JPEG, frame_id=ref,
                                       image_kind='keyframe', heading_bucket='东' if i else '北'))
            agent._trim_frames()
        self.assertEqual(len(agent.frames), 12)
        self.assertIn('f0', agent.frames)
        self.assertNotIn('f1', agent.frames)
        kept = fit(agent.messages, 100_000)
        self.assertTrue(all(m['frame_id'] in agent.frames for m in kept if 'image' in m))
        self.assertIn('已过期', kept[2]['text'])

    def test_qwen_client_parses_optional_seen_field(self):
        client = QwenClient('http://localhost:8000/v1', 'local-qwen')
        content = json.dumps({
            'thought': '看到了叉车',
            'seen': ['黄色叉车', '货架'],
            'name': 'look',
            'arguments': {},
        }, ensure_ascii=False)
        body = json.dumps({'choices': [{'finish_reason': 'stop', 'message': {'content': content}}]}).encode()
        sock = WireSocket(http_response(body))
        with unittest.mock.patch('socket.create_connection', return_value=sock):
            reply = client.decide(CONTEXT, tools=schemas({'look'}), timeout=2)
        self.assertEqual(reply['seen'], ['黄色叉车', '货架'])
        self.assertEqual(reply['call'], LOOK)
        _, _, req = sock.request()
        branch = req['structured_outputs']['json']['anyOf'][0]
        self.assertIn('seen', branch['properties'])

    def test_runtime_injects_facing_seen_notes_and_ego_turn_cues(self):
        async def run():
            body = FakeBody()
            body.current = body.current.__class__(
                'airborne_hold', True, 'p1', 100, 90.0, (0.0, 0.0, -1.85), True, True
            )
            step1 = call('look')
            step2 = dict(call('turn', yaw_delta_deg=90.0), seen=['黄色叉车', '标牌A'])
            step3 = dict(call('zoom', frame_id='f2', roi=[0.2, 0.2, 0.8, 0.8]), seen=['橙色桶'])
            model = ScriptedModel(step1, step2, step3, speech('完成。'))
            agent = Agent(model, body)
            res = await agent.run('环视一下')
            self.assertEqual(res['status'], 'spoken')
            # First step has facing but no scan yet.
            s0 = model.said(0)
            self.assertIn('东(90°,相对初始正前)', s0)
            self.assertNotIn('"scan":', s0)
            # After look + seen + turn (+90 to South): f1 is now 左转90° with notes 黄色叉车/标牌A!
            s2 = model.said(2)
            self.assertIn('南(180°,相对初始右侧+90°)', s2)
            self.assertIn('f1[东90°,左转90°]:黄色叉车/标牌A', s2)
            self.assertIn('f2[南180°,正前]', s2)
            self.assertIn('"uncovered":', s2)
            # After zoom with seen=['橙色桶'], note attaches to f2 (still South).
            s3 = model.said(3)
            self.assertIn('f2[南180°,正前]:橙色桶', s3)
        asyncio.run(run())


def latest_status(model, index):
    return json.loads(model.requests[index][0][-1]['text'].rsplit('[状态] ', 1)[1])


class MemoryLifecycleTests(unittest.TestCase):
    def capture(self, memory, ref, *notes):
        memory.record_capture(ref, 0.)
        memory.record_seen(notes, ref)

    def question(self, memory):
        self.capture(memory, 'f1', 'S-01桶区')
        self.capture(memory, 'f2', 'W-01桶区')
        memory.record_question('t1', '检查桶区', '检查 S-01 还是 W-01？')

    def test_note_archive_outlives_view_window_without_claiming_image_access(self):
        memory = SpatialMemory()
        self.capture(memory, 'f0', 'S-01桶区')
        for i in range(1, MAX_LOGGED_FRAMES + 2):
            self.capture(memory, f'f{i}')
        self.assertNotIn('f0', [f.frame_id for f in memory.frames])
        row, = memory.scan_summary(0., history_query='检查S-01', available_frame_ids=set())['history']
        self.assertEqual(row, dict(frame_id='f0', seen=['S-01桶区'], image_available=False))

    def test_zoom_notes_can_update_an_archived_frame_without_changing_capture_order(self):
        memory = SpatialMemory()
        self.capture(memory, 'f0', 'S-01桶区')
        for i in range(1, MAX_LOGGED_FRAMES + 2):
            self.capture(memory, f'f{i}')
        memory.record_seen(['黄色警示牌'], 'f0', call_id='model-zoom')
        row, = memory.scan_summary(0., history_query='查警示牌')['history']
        self.assertEqual(row['frame_id'], 'f0')
        self.assertEqual(row['seen_call_ids'], {'黄色警示牌': 'model-zoom'})
        self.assertEqual(memory.latest_frame_id, f'f{MAX_LOGGED_FRAMES + 1}')

    def test_archive_is_bounded_and_reused_frame_id_replaces_old_notes(self):
        memory = SpatialMemory()
        self.capture(memory, 'f0', 'S-01桶区')
        for i in range(1, MAX_OBSERVATIONS + 1):
            self.capture(memory, f'f{i}')
        self.assertNotIn('history', memory.scan_summary(0., history_query='查S-01'))
        self.capture(memory, 'f1', 'W-01桶区')
        self.capture(memory, 'f1', 'E-01桶区')
        self.capture(memory, 'f2')
        self.assertNotIn('history', memory.scan_summary(0., history_query='查W-01'))

    def test_history_has_a_serialized_character_budget(self):
        memory = SpatialMemory()
        for i in range(5):
            memory.record_capture(f'f{i}', 0., call_id='c' * 50)
            memory.record_seen([f'第{i}批黄色叉车', f'第{i}批红色叉车', f'第{i}批蓝色叉车'], call_id='m' * 50)
        history = memory.scan_summary(0., history_query='检查叉车')['history']
        size = len(json.dumps(history, ensure_ascii=False, separators=(',', ':')))
        self.assertLessEqual(size, MAX_HISTORY_CHARS)
        self.assertLess(len(history), 3)

    def test_provenance_stays_with_matching_note(self):
        memory = SpatialMemory()
        memory.record_capture('f1', 0., call_id='capture-1')
        memory.record_seen(['黄色叉车'], 'f1', call_id='model-1')
        memory.record_seen(['黄色警示牌'], 'f1', call_id='model-2')
        self.capture(memory, 'f2')
        row, = memory.scan_summary(0., history_query='检查警示牌')['history']
        self.assertEqual(row['capture_call_id'], 'capture-1')
        self.assertEqual(row['seen_call_ids'], {'黄色警示牌': 'model-2'})

    def test_explicit_choice_continuation_correction_and_new_task(self):
        memory = SpatialMemory()
        self.question(memory)
        memory.begin_turn('t2', 'S-01', 'operator')
        self.assertEqual(memory.task_summary()['selected_id'], 'S-01')
        self.assertEqual(memory.task_summary()['selection_turn_id'], 't2')
        memory.begin_turn('t3', '继续检查它', 'operator')
        self.assertIn('S-01', memory.history_query('继续检查它'))
        memory.begin_turn('t4', '改查W-01', 'operator')
        self.assertEqual(memory.task_summary()['selected_id'], 'W-01')
        memory.begin_turn('t5', '降落', 'operator')
        self.assertIsNone(memory.task_summary())
        self.assertEqual(memory.history_query('降落'), '降落')

    def test_uncertain_or_negative_choices_do_not_create_selection(self):
        for instruction in ('那个', 'S-01还是W-01', '不要S-01', 'S-010', '可能不是S-01，是W-01',
                            '如果选S-01呢', 'S-01在哪里'):
            with self.subTest(instruction=instruction):
                memory = SpatialMemory()
                self.question(memory)
                memory.begin_turn('t2', instruction, 'operator')
                summary = memory.task_summary()
                self.assertTrue(summary is None or 'selected_id' not in summary)

    def test_question_cannot_promote_unobserved_candidate_to_user_selection(self):
        memory = SpatialMemory()
        self.capture(memory, 'f1', 'S-01桶区')
        memory.record_question('t1', '检查桶区', 'S-01还是X-99？')
        self.assertEqual(memory.task_summary()['candidate_ids'], ['S-01'])
        memory.begin_turn('t2', 'X-99', 'operator')
        self.assertIsNone(memory.task_summary())

    def test_question_snapshot_is_bounded(self):
        memory = SpatialMemory()
        memory.record_question('t1', '任务' * 1000, '问题' * 1000)
        self.assertEqual(len(memory.task_summary()['instruction']), 160)
        self.assertEqual(len(memory.task_summary()['question']), 160)

    def test_new_pose_epoch_clears_geometry_archive_and_selection(self):
        memory = SpatialMemory()
        memory.synchronize_pose_epoch('p1')
        self.question(memory)
        memory.record_range('f2', 3., point_local_m=[3., 0., 0.])
        memory.begin_turn('t2', 'S-01', 'operator')
        memory.synchronize_pose_epoch('p1')
        self.assertIsNotNone(memory.task_summary())
        memory.synchronize_pose_epoch('p2')
        self.assertIsNone(memory.scan_summary())
        self.assertEqual(memory.landmarks, [])
        self.assertIsNone(memory.task_summary())
        self.capture(memory, 'f3')
        self.assertNotIn('history', memory.scan_summary(0., history_query='查S-01'))

    def test_runtime_remembers_choice_after_messages_are_pruned(self):
        async def run():
            question = dict(speech('检查S-01还是W-01？'), stop_reason='need_user_choice')
            model = ScriptedModel(question, speech('选定S-01。'), speech('继续。'), speech('降落。'))
            body = FakeBody()
            agent = Agent(model, body)
            self.question(agent.memory)
            # The model's question is recorded only when it actually yields for a choice.
            await agent.run('检查桶区')
            await agent.run('S-01')
            self.assertEqual(latest_status(model, 1)['memory_task']['selected_id'], 'S-01')
            agent.messages.clear()
            await agent.run('继续检查它')
            status = latest_status(model, 2)
            self.assertEqual(status['memory_task']['selected_id'], 'S-01')
            self.assertEqual(status['scan']['history'][0]['frame_id'], 'f1')
            await agent.run('降落')
            self.assertNotIn('memory_task', latest_status(model, 3))
        asyncio.run(run())

    def test_runtime_resets_old_selection_when_pose_epoch_changes(self):
        async def run():
            model = ScriptedModel(speech('好。'))
            body = FakeBody()
            agent = Agent(model, body)
            agent.memory.synchronize_pose_epoch('p1')
            self.question(agent.memory)
            agent.memory.begin_turn('t2', 'S-01', 'operator')
            body.current = replace(body.current, pose_epoch='p2')
            await agent.run('继续检查它')
            status = latest_status(model, 0)
            self.assertNotIn('scan', status)
            self.assertNotIn('memory_task', status)
        asyncio.run(run())


class MemoryRefinementTests(unittest.TestCase):
    def test_replacing_a_frame_clears_its_old_measurements(self):
        memory = SpatialMemory()
        memory.record_capture('f1', 0.)
        memory.record_seen(['旧货架'])
        memory.record_range('f1', 4., point_local_m=[4., 0., 0.])
        memory.record_capture('f1', 90.)
        memory.record_seen(['新货架'])
        scan = memory.scan_summary(90.)
        self.assertNotIn('points', scan)
        self.assertEqual([lm.label for lm in memory.landmarks], ['新货架'])

    def memory_with_question(self):
        memory = SpatialMemory()
        for ref, label in (('f1', 'S-01桶区'), ('f2', 'W-01桶区')):
            memory.record_capture(ref, 0.)
            memory.record_seen([label], ref)
        memory.record_question('original-task', '检查桶区隐患', '检查S-01还是W-01？')
        return memory

    def test_explicit_correction_replaces_choice_and_excludes_rejected_target(self):
        memory = self.memory_with_question()
        memory.begin_turn('t2', 'S-01', 'operator')
        memory.begin_turn('t3', '不是S-01，是W-01', 'operator')
        summary = memory.task_summary()
        self.assertEqual(summary['selected_id'], 'W-01')
        self.assertEqual(summary['excluded_ids'], ['S-01'])
        self.assertEqual(summary['selection_turn_id'], 't3')
        self.assertEqual(memory.recall('查S-01'), [])
        self.assertIn('W-01', memory.history_query('继续检查它'))

    def test_rejection_never_automatically_selects_the_other_candidate(self):
        memory = self.memory_with_question()
        memory.begin_turn('t2', '不要S-01', 'operator')
        summary = memory.task_summary()
        self.assertEqual(summary['candidate_ids'], ['W-01'])
        self.assertNotIn('selected_id', summary)
        self.assertEqual(memory.recall('查S-01'), [])
        memory.begin_turn('t3', '选S-01', 'operator')
        self.assertEqual(memory.task_summary()['selected_id'], 'S-01')
        self.assertNotIn('excluded_ids', memory.task_summary())

    def test_repeated_question_preserves_original_goal_and_rejected_candidates(self):
        memory = self.memory_with_question()
        memory.begin_turn('t2', '不要S-01', 'operator')
        memory.record_question('later-task', '不要S-01', 'S-01还是W-01？')
        summary = memory.task_summary()
        self.assertEqual(summary['task_id'], 'original-task')
        self.assertEqual(summary['instruction'], '检查桶区隐患')
        self.assertEqual(summary['candidate_ids'], ['W-01'])
        memory.begin_turn('t3', '选W-01', 'operator')
        memory.record_question('third-task', '继续检查它', '请确认W-01？')
        self.assertEqual(memory.task_summary()['instruction'], '检查桶区隐患')
        self.assertNotIn('selected_id', memory.task_summary())

    def test_frame_reference_retrieves_original_frame_even_if_notes_are_represented(self):
        memory = self.memory_with_question()
        scan = memory.scan_summary(0., history_query='回看图f2', available_frame_ids={'f2'})
        self.assertEqual(scan['history'], [dict(frame_id='f2', seen=['W-01桶区'], image_available=True)])
        self.assertEqual(memory.recall('回看f20'), [])
        memory.record_capture('f3', 0.)
        self.assertEqual(memory.recall('回看f3'), [dict(frame_id='f3', seen=[])])

    def test_frame_reference_does_not_match_a_target_identifier_suffix(self):
        memory = SpatialMemory()
        memory.record_capture('f1', 0.)
        memory.record_seen(['R-F1设备'])
        self.assertEqual(memory.recall('检查R-F1'), [dict(frame_id='f1', seen=['R-F1设备'])])
        self.assertEqual(memory.recall('检查R-F10'), [])

    def test_complete_phrase_ranks_before_newer_partial_matches(self):
        memory = SpatialMemory()
        for i, label in enumerate(('黄色警示牌', '第一处红色警示牌', '第二处红色警示牌', '第三处红色警示牌')):
            memory.record_capture(f'f{i}', 0.)
            memory.record_seen([label])
        rows = memory.recall('检查黄色警示牌')
        self.assertEqual(rows[0]['frame_id'], 'f0')
        self.assertEqual(len(rows), 3)

    def test_runtime_applies_correction_before_the_next_model_request(self):
        async def run():
            model = ScriptedModel(speech('好。'))
            agent = Agent(model, FakeBody())
            agent.memory = self.memory_with_question()
            agent.memory.begin_turn('t2', 'S-01', 'operator')
            await agent.run('不是S-01，是W-01')
            status = latest_status(model, 0)
            self.assertEqual(status['memory_task']['selected_id'], 'W-01')
            self.assertEqual(status['memory_task']['excluded_ids'], ['S-01'])
            self.assertNotIn('history', status['scan'])
        asyncio.run(run())
