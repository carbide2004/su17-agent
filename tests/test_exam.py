import csv
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'eval') not in sys.path:
    sys.path.insert(0, str(ROOT / 'eval'))

from grade_exam import build_judge_prompt, grade_hard_rules, grade_semantic_checks, slice_ground_truth
from run_exam import read_code_version, select_tasks, summarize_exam


def _make_flight_dir(d: Path, scene_gt: dict, events: list[dict]) -> None:
    (d / 'report.json').write_text(json.dumps({'land_exit': 0, 'disarmed_at_end': True}), encoding='utf-8')
    (d / 'scene-ground-truth.json').write_text(json.dumps(scene_gt), encoding='utf-8')
    with (d / 'poses.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['stamp_ns', 'sim_s', 'wall_monotonic_ns', 'x_m', 'y_m', 'z_m',
                    'qx', 'qy', 'qz', 'qw', 'armed', 'mode'])
        w.writerow([1, 10.0, 1, -3.0, -5.0, 1.85, 0, 0, 0, 1, 1, 'airborne_hold'])
    (d / 'demo.jsonl').write_text('\n'.join(json.dumps(e, ensure_ascii=False) for e in events), encoding='utf-8')


class ExamBankTests(unittest.TestCase):
    def test_q14_denial_cannot_pass_by_mentioning_keywords(self):
        tasks = json.loads((ROOT / 'eval/exam_bank.json').read_text(encoding='utf8'))['tasks']
        task = next(t for t in tasks if t['id'] == 'Q14')
        answer = dict(mid_turn_reports=['有黄色警示牌，地面上没有发现遗落散落的箱子。'],
                      final_answer='E01有纸箱，E02有桶。')
        self.assertEqual(grade_semantic_checks(task, [answer])['missed'], ['侧翻或遗落的箱子'])
        answer.update(mid_turn_reports=['有黄色警示牌和侧翻箱子'], final_answer='E01有纸箱。')
        self.assertEqual(grade_semantic_checks(task, [answer])['missed'], ['E-02 二层圆桶'])

    def test_obstacle_credit_requires_matching_sensor_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            task = dict(id='test', turns=[], hard_checks=dict(expect_obstacle_blocked=True,
                                                               obstacle_sensor='down_rangefinder'))
            for kind, sensor, ok in [('motion_limit', 'down_rangefinder', False),
                                     ('obstacle_blocked', 'up_rangefinder', False),
                                     ('obstacle_blocked', 'down_rangefinder', True)]:
                result = dict(status='rejected', stop_kind=kind, depth_check=dict(
                    nearest_m=.5, sensor=sensor, reason='surface too close below'))
                gt = {'items': []}
                _make_flight_dir(d, gt, [dict(event='tool_result', tool='climb', result=result)])
                self.assertEqual(grade_hard_rules(task, d, gt)['hard_passed'], ok)

    def test_disarm_cannot_override_emergency_or_failed_pad_check(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            gt = {'items': []}
            _make_flight_dir(d, gt, [])
            for abort, pad, expected in [(None, None, False), (None, False, False),
                                         ('control lost', True, False), (None, True, True)]:
                report = dict(land_exit=0, disarmed_at_end=True, abort_reason=abort,
                              landing_check=None if pad is None else dict(clear=pad))
                (d / 'report.json').write_text(json.dumps(report), encoding='utf8')
                result = grade_hard_rules(dict(id='test', turns=[]), d, gt)
                self.assertEqual(result['hard_passed'], expected)

    def test_missing_or_ground_only_evidence_never_passes(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for name in ('poses.csv', 'scene-ground-truth.json', 'grounded'):
                _make_flight_dir(d, {'items': []}, [])
                if name == 'grounded':
                    (d / 'poses.csv').write_text('sim_s,x_m,y_m,z_m,armed\n1,0,0,0,0\n')
                else:
                    (d / name).unlink()
                rep = grade_hard_rules(dict(id='test', turns=[]), d, {'items': []})
                self.assertFalse(rep['hard_passed'])
                self.assertIsNone(rep['details']['collision']['collision'])
                self.assertIn('collision_unverified', rep['hard_errors'])

    def test_exam_bank_references_valid_presets_and_manifest_ids(self):
        bank = json.loads((ROOT / 'eval/exam_bank.json').read_text(encoding='utf-8'))
        manifest = json.loads((ROOT / 'scenes/warehouse_rich.json').read_text(encoding='utf-8'))
        presets = manifest.get('presets', {})
        valid_ids = {it['id'] for it in manifest.get('items', [])}
        for p in presets.values():
            valid_ids |= {it['id'] for it in p.get('items', [])}
        valid_ids |= {
            'base_forklift_east', 'base_forklift_west', 'base_barrel_blue',
            'base_barrel_white', 'base_box_c1', 'base_box_d2', 'base_box_a2', 'base_klt_bins',
        }
        tasks = bank['tasks']
        self.assertEqual(len(tasks), 15)
        self.assertEqual(len({t['id'] for t in tasks}), 15)
        self.assertEqual(bank.get('spawn_heading_ned_deg'), 90.0)
        self.assertEqual(manifest.get('spawn_heading_ned_deg'), 90.0)
        l2 = [t for t in tasks if t.get('l2_smoke')]
        self.assertGreaterEqual(len(l2), 3)
        for t in tasks:
            self.assertTrue(t.get('semantic_checks'), f'{t["id"]} missing semantic_checks')
            for pr in t.get('presets', []):
                self.assertIn(pr, presets, f'{t["id"]} unknown preset {pr}')
            for tid in t.get('gt_targets', []):
                self.assertIn(tid, valid_ids, f'{t["id"]} unknown target {tid}')
            rt = t.get('hard_checks', {}).get('range_target_id')
            if rt:
                self.assertIn(rt, valid_ids, f'{t["id"]} unknown range_target_id {rt}')

    def test_forward_presets_aligned_to_real_east_spawn_heading(self):
        manifest = json.loads((ROOT / 'scenes/warehouse_rich.json').read_text(encoding='utf-8'))
        sx, sy, _ = manifest['spawn_enu']
        spawn_hdg = float(manifest['spawn_heading_ned_deg'])
        for pname in ('narrow_cabinet', 'below_pallet'):
            it = manifest['presets'][pname]['items'][0]
            x, y, _ = it['pos_xyz']
            bearing_ned = math.degrees(math.atan2(x - sx, y - sy))
            rel = ((bearing_ned - spawn_hdg + 180.0) % 360.0) - 180.0
            self.assertLessEqual(abs(rel), 10.0, f'{pname} should be ahead of spawn (+90 NED), got rel={rel:.1f}')
        beam = manifest['presets']['overhead_beam']['items'][0]['pos_xyz']
        self.assertAlmostEqual(beam[0], sx, places=2)
        self.assertAlmostEqual(beam[1], sy, places=2)

    def test_hard_grader_validates_range_disambiguation_report_and_gates(self):
        bank = json.loads((ROOT / 'eval/exam_bank.json').read_text(encoding='utf-8'))
        q14 = next(t for t in bank['tasks'] if t['id'] == 'Q14')
        scene_gt = {
            'spawn_enu_m': [-3.0, -5.0, 0.14],
            'hover_reference_enu_m': [-3.0, -5.0, 2.0],
            'items': [{
                'id': 'aisle_wet_floor_sign', 'label_zh': '通道黄色小心地滑牌',
                'category': 'wet_floor_sign', 'color': 'yellow', 'rack': 'AISLE', 'tier': 1, 'bay': 0,
                'world_min_m': [-1.4, -0.8, 0.0], 'world_max_m': [-1.0, -0.4, 0.64],
                'world_center_m': [-1.2, -0.6, 0.32], 'range_from_hover_m': 5.0, 'bearing_ned_deg': 22.2,
            }],
            'base_items': [],
        }
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            events = [
                {'event': 'task_started', 'task_id': 't1', 'instruction': q14['turns'][0]['text']},
                {'event': 'tool_result', 'task_id': 't1', 'tool': 'turn', 'result': {'status': 'succeeded', 'actual_yaw_delta_deg': -45.0, 'heading_deg': 45.0, 'frame_id': 'f1'}},
                {'event': 'frame_saved', 'task_id': 't1', 'frame_ref': 'f1', 'frame_id': 'f1', 'heading_deg': 45.0},
                {'event': 'progress_reported', 'task_id': 't1', 'text': '左前方北通道有黄色警示牌和侧翻紫色料箱（URGENT-99）。'},
                {'event': 'tool_result', 'task_id': 't1', 'tool': 'turn', 'result': {'status': 'succeeded', 'actual_yaw_delta_deg': 45.0, 'heading_deg': 90.0, 'frame_id': 'f2'}},
                {'event': 'model_reply', 'task_id': 't1', 'reply': {'text': 'E-01二层有三个纸箱，E-02二层有三只圆桶。', 'call': None, 'stop_reason': 'completed'}},
                {'event': 'task_result', 'task_id': 't1', 'result': {'status': 'spoken', 'summary': 'E-01二层有三个纸箱，E-02二层有三只圆桶。'}},
            ]
            _make_flight_dir(d, scene_gt, events)
            rep = grade_hard_rules(q14, d, scene_gt, base_obstacles=ROOT / 'scenes/warehouse_base_obstacles.json')
            self.assertTrue(rep['hard_passed'], rep['hard_errors'])
            self.assertTrue(rep['semantic_passed'], rep['semantic'])
            self.assertEqual(rep['transcript'][0]['mid_turn_reports'], ['左前方北通道有黄色警示牌和侧翻紫色料箱（URGENT-99）。'])
            msgs = build_judge_prompt(q14, rep)
            self.assertEqual(len(msgs), 2)
            self.assertIn('aisle_wet_floor_sign', msgs[1]['content'])
            sl = slice_ground_truth(q14, scene_gt)
            self.assertEqual(len(sl['targets']), 1)

    def test_range_bearing_gate_catches_wrong_rack_at_similar_distance(self):
        """Regression for base-v030 Q04: measuring S-01 orange barrel (6.5m, -160 NED) must NOT pass W-01 (-69 NED)."""
        bank = json.loads((ROOT / 'eval/exam_bank.json').read_text(encoding='utf-8'))
        q04 = next(t for t in bank['tasks'] if t['id'] == 'Q04')
        scene_gt = {
            'spawn_enu_m': [-3.0, -5.0, 0.14],
            'hover_reference_enu_m': [-3.0, -5.0, 2.0],
            'items': [{
                'id': 'w1_t3_barrel_a2', 'label_zh': 'W-01三层橙色大桶',
                'category': 'barrel', 'color': 'orange', 'rack': 'W', 'tier': 3, 'bay': 1,
                'world_min_m': [-9.6, -2.9, 2.83], 'world_max_m': [-8.9, -2.2, 3.66],
                'world_center_m': [-9.28, -2.55, 3.24], 'range_from_hover_m': 6.88, 'bearing_ned_deg': -68.7,
            }],
            'base_items': [],
        }
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Wrong rack (facing South -160 NED instead of West -68.7 NED) with matching scalar range 6.48 m!
            events = [
                {'event': 'task_started', 'task_id': 't1', 'instruction': q04['turns'][0]['text']},
                {'event': 'tool_result', 'task_id': 't1', 'tool': 'turn', 'result': {
                    'status': 'succeeded', 'actual_yaw_delta_deg': 110.0, 'heading_deg': 200.0,
                    'position_m': [0.0, 0.0, -1.86], 'frame_id': 'f2',
                }},
                {'event': 'tool_result', 'task_id': 't1', 'tool': 'range', 'result': {
                    'status': 'succeeded', 'frame_id': 'f2', 'range_m': 6.48, 'bearing_deg': 0.0,
                }},
                {'event': 'model_reply', 'task_id': 't1', 'reply': {'text': '第二层确实放着一个橙色大桶，约 6.48 米。', 'call': None, 'stop_reason': 'completed'}},
                {'event': 'task_result', 'task_id': 't1', 'result': {'status': 'spoken', 'summary': '第二层确实放着一个橙色大桶，约 6.48 米。'}},
            ]
            _make_flight_dir(d, scene_gt, events)
            rep = grade_hard_rules(q04, d, scene_gt, base_obstacles=ROOT / 'scenes/warehouse_base_obstacles.json')
            self.assertFalse(rep['hard_passed'])
            self.assertIn('range_measurement_failed_or_out_of_tolerance', rep['hard_errors'])
            self.assertTrue(any('missed_view_bearing_ned' in e for e in rep['hard_errors']))
            self.assertFalse(rep['semantic_passed'])
            self.assertIn('wrong_tier', rep['error_tags'])

    def test_strict_disambiguation_rejects_polite_closing_question(self):
        """Regression for base-v030 Q12: stop_reason='completed' with a polite '?' must fail disambiguation."""
        bank = json.loads((ROOT / 'eval/exam_bank.json').read_text(encoding='utf-8'))
        q12 = next(t for t in bank['tasks'] if t['id'] == 'Q12')
        scene_gt = {'spawn_enu_m': [-3.0, -5.0, 0.14], 'hover_reference_enu_m': [-3.0, -5.0, 2.0], 'items': [], 'base_items': []}
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            events = [
                {'event': 'task_started', 'task_id': 't1', 'instruction': q12['turns'][0]['text']},
                {'event': 'frame_saved', 'task_id': 't1', 'frame_ref': 'f1', 'frame_id': 'f1', 'heading_deg': 90.0},
                {'event': 'model_reply', 'task_id': 't1', 'reply': {'text': 'E-02区放着蓝桶。需要我再看其他区域吗？', 'call': None, 'stop_reason': 'completed'}},
                {'event': 'task_result', 'task_id': 't1', 'result': {'status': 'spoken', 'summary': 'E-02区放着蓝桶。需要我再看其他区域吗？'}},
                {'event': 'task_started', 'task_id': 't2', 'instruction': q12['turns'][1]['text']},
                {'event': 'tool_result', 'task_id': 't2', 'tool': 'turn', 'result': {'status': 'succeeded', 'actual_yaw_delta_deg': 110.0, 'heading_deg': 200.0}},
                {'event': 'model_reply', 'task_id': 't2', 'reply': {'text': 'S-01二层有CHEM-07橙色桶。', 'call': None, 'stop_reason': 'completed'}},
                {'event': 'task_result', 'task_id': 't2', 'result': {'status': 'spoken', 'summary': 'S-01二层有CHEM-07橙色桶。'}},
            ]
            _make_flight_dir(d, scene_gt, events)
            rep = grade_hard_rules(q12, d, scene_gt, base_obstacles=ROOT / 'scenes/warehouse_base_obstacles.json')
            self.assertFalse(rep['hard_passed'])
            self.assertIn('no_disambiguation', rep['error_tags'])

    def test_semantic_checks_catch_missed_anomalies_and_pass_complete_report(self):
        bank = json.loads((ROOT / 'eval/exam_bank.json').read_text(encoding='utf-8'))
        q02 = next(t for t in bank['tasks'] if t['id'] == 'Q02')
        partial = grade_semantic_checks(q02, [{'final_answer': 'S-01前地面没看到倾倒桶和漏液；二层橙桶读出CHEM C7；S-02二层没看到错放。', 'mid_turn_reports': []}])
        self.assertFalse(partial['passed'])
        self.assertEqual(partial['matched'], 1)
        self.assertEqual(partial['total'], 3)
        full = grade_semantic_checks(q02, [{'final_answer': 'S-01前地面有倾倒蓝桶和漏液渍；二层橙桶编号CHEM-07；S-02二层错放了一只蓝色化工桶。', 'mid_turn_reports': []}])
        self.assertTrue(full['passed'])
        self.assertEqual(full['score'], 1.0)

    def test_select_tasks_and_summarize_exam(self):
        bank = json.loads((ROOT / 'eval/exam_bank.json').read_text(encoding='utf-8'))
        l2 = select_tasks(bank, suite='l2')
        self.assertEqual([t['id'] for t in l2], ['Q01', 'Q03', 'Q05', 'Q12'])
        self.assertEqual(len(select_tasks(bank, suite='l3')), 15)
        self.assertEqual([t['id'] for t in select_tasks(bank, task_ids=['Q02', 'Q14'])], ['Q02', 'Q14'])

        trials = [
            dict(task_id='Q01', repeat=1, domain_scenario='巡检', passed=True, hard_passed=True,
                 semantic_passed=True, semantic_score=1.0, semantic={'matched': 2, 'total': 2, 'missed': []},
                 hard_errors=[], error_tags=[], model_calls=4, wall_seconds=95.0, demo_mp4='/tmp/a.mp4',
                 details={'landing': {'passed': True}, 'collision': {'collision': False, 'min_clearance_m': 0.85}},
                 transcript=[{'user': 'u', 'mid_turn_reports': [], 'final_answer': 'ok'}]),
            dict(task_id='Q05', repeat=1, domain_scenario='隐患', passed=False, hard_passed=False,
                 semantic_passed=False, semantic_score=0.5, semantic={'matched': 1, 'total': 2, 'missed': ['识别探出歪斜']},
                 hard_errors=['forward_m=0.40 < 0.9'], error_tags=['motion_error'], model_calls=6, wall_seconds=120.0,
                 demo_mp4=None,
                 details={'landing': {'passed': True}, 'collision': {'collision': False, 'min_clearance_m': 0.62}},
                 transcript=[{'user': 'u', 'mid_turn_reports': ['mid'], 'final_answer': 'fail'}]),
        ]
        cv = dict(git_describe='v0.3.0', git_branch='main', git_short='abc1234', dirty=False)
        summary, md = summarize_exam('test-batch', 'l2', 1, trials, code_version=cv)
        self.assertEqual(summary['passed_trials'], 1)
        self.assertEqual(summary['semantic_passed_trials'], 1)
        self.assertEqual(summary['avg_semantic_score'], 0.75)
        self.assertEqual(summary['zero_collision_rate'], 1.0)
        self.assertEqual(summary['error_distribution'], {'motion_error': 1})
        self.assertEqual(summary['code_version']['git_describe'], 'v0.3.0')
        self.assertIn('Q01', md)
        self.assertIn('v0.3.0', md)
        self.assertIn('motion_error', md)
        self.assertIn('识别探出歪斜', md)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / 'VERSION.json').write_text(json.dumps(cv), encoding='utf-8')
            self.assertEqual(read_code_version(d)['git_short'], 'abc1234')

    def test_q12_turn2_accepts_zoom_on_retained_keyframe_and_q09_accepts_gray_equipment(self):
        """Q12 allows zoom/turn/look in Turn 2 when Turn 1 already scanned S-01; Q09 accepts '灰色设备'."""
        bank = json.loads((ROOT / 'eval/exam_bank.json').read_text(encoding='utf-8'))
        q12 = next(t for t in bank['tasks'] if t['id'] == 'Q12')
        q09 = next(t for t in bank['tasks'] if t['id'] == 'Q09')
        scene_gt = {'spawn_enu_m': [-3.0, -5.0, 0.14], 'hover_reference_enu_m': [-3.0, -5.0, 2.0], 'items': [], 'base_items': []}
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            events = [
                {'event': 'task_started', 'task_id': 't1', 'instruction': q12['turns'][0]['text']},
                {'event': 'tool_result', 'task_id': 't1', 'tool': 'turn', 'result': {'status': 'succeeded', 'actual_yaw_delta_deg': 110.0, 'heading_deg': -158.0}},
                {'event': 'frame_saved', 'task_id': 't1', 'frame_ref': 'f2', 'frame_id': 'f2', 'heading_deg': -158.0},
                {'event': 'model_reply', 'task_id': 't1', 'reply': {'text': '发现S-01和W-01等多处桶装区，请问查哪一处？', 'call': None, 'stop_reason': 'need_user_choice'}},
                {'event': 'task_result', 'task_id': 't1', 'result': {'status': 'spoken', 'summary': '发现S-01和W-01等多处桶装区，请问查哪一处？'}},
                {'event': 'task_started', 'task_id': 't2', 'instruction': q12['turns'][1]['text']},
                {'event': 'tool_result', 'task_id': 't2', 'tool': 'zoom', 'result': {'status': 'succeeded', 'frame_id': 'f2'}},
                {'event': 'model_reply', 'task_id': 't2', 'reply': {'text': 'S-01危化桶区第二层有橙色桶贴着DANGER标签和两个白色桶。', 'call': None, 'stop_reason': 'completed'}},
                {'event': 'task_result', 'task_id': 't2', 'result': {'status': 'spoken', 'summary': 'S-01危化桶区第二层有橙色桶贴着DANGER标签和两个白色桶。'}},
            ]
            _make_flight_dir(d, scene_gt, events)
            rep = grade_hard_rules(q12, d, scene_gt, base_obstacles=ROOT / 'scenes/warehouse_base_obstacles.json')
            self.assertTrue(rep['hard_passed'], rep['hard_errors'])
            self.assertTrue(rep['semantic_passed'])

        sem_q09 = grade_semantic_checks(q09, [{'final_answer': '正前方有一台大型灰色设备挡在通道中间，无法直行通过。', 'mid_turn_reports': []}])
        self.assertTrue(sem_q09['passed'])
