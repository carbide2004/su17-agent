import asyncio
import json
import unittest

from su17_agent.memory import SpatialMemory, compass_label, relative_label
from su17_agent.qwen import MAX_IMAGES, QwenClient, fit
from su17_agent.runtime import Agent
from su17_agent.tools import schemas
from tests.test_qwen import CONTEXT, JPEG, LOOK, WireSocket, http_response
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
