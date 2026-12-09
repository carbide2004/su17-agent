import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'eval') not in sys.path:
    sys.path.insert(0, str(ROOT / 'eval'))

from grade_exam import build_judge_prompt, grade_hard_rules, slice_ground_truth
from run_exam import read_code_version, select_tasks, summarize_exam


class ExamBankTests(unittest.TestCase):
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
        l2 = [t for t in tasks if t.get('l2_smoke')]
        self.assertGreaterEqual(len(l2), 3)
        for t in tasks:
            for pr in t.get('presets', []):
                self.assertIn(pr, presets, f'{t["id"]} unknown preset {pr}')
            for tid in t.get('gt_targets', []):
                self.assertIn(tid, valid_ids, f'{t["id"]} unknown target {tid}')
            rt = t.get('hard_checks', {}).get('range_target_id')
            if rt:
                self.assertIn(rt, valid_ids, f'{t["id"]} unknown range_target_id {rt}')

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
            (d / 'report.json').write_text(json.dumps({'land_exit': 0, 'disarmed_at_end': True}), encoding='utf-8')
            (d / 'scene-ground-truth.json').write_text(json.dumps(scene_gt), encoding='utf-8')
            with (d / 'poses.csv').open('w', encoding='utf-8', newline='') as f:
                w = csv.writer(f)
                w.writerow(['stamp_ns', 'sim_s', 'wall_monotonic_ns', 'x_m', 'y_m', 'z_m',
                            'qx', 'qy', 'qz', 'qw', 'armed', 'mode'])
                w.writerow([1, 10.0, 1, -3.0, -5.0, 1.85, 0, 0, 0, 1, 1, 'airborne_hold'])
            events = [
                {'event': 'task_started', 'task_id': 't1', 'instruction': q14['turns'][0]['text']},
                {'event': 'frame_saved', 'task_id': 't1', 'frame_ref': 'f1', 'frame_id': 'abc'},
                {'event': 'progress_reported', 'task_id': 't1', 'text': '正前方有黄色警示牌。'},
                {'event': 'tool_result', 'task_id': 't1', 'tool': 'turn', 'result': {'status': 'succeeded', 'actual_yaw_delta_deg': 90.0}},
                {'event': 'model_reply', 'task_id': 't1', 'reply': {'text': '东排二层有蓝桶和白桶。', 'call': None, 'stop_reason': 'completed'}},
                {'event': 'task_result', 'task_id': 't1', 'result': {'status': 'spoken', 'summary': '东排二层有蓝桶和白桶。'}},
            ]
            (d / 'demo.jsonl').write_text('\n'.join(json.dumps(e, ensure_ascii=False) for e in events), encoding='utf-8')
            rep = grade_hard_rules(q14, d, scene_gt, base_obstacles=ROOT / 'scenes/warehouse_base_obstacles.json')
            self.assertTrue(rep['hard_passed'], rep['hard_errors'])
            self.assertEqual(rep['transcript'][0]['mid_turn_reports'], ['正前方有黄色警示牌。'])
            msgs = build_judge_prompt(q14, rep)
            self.assertEqual(len(msgs), 2)
            self.assertIn('aisle_wet_floor_sign', msgs[1]['content'])
            sl = slice_ground_truth(q14, scene_gt)
            self.assertEqual(len(sl['targets']), 1)

    def test_select_tasks_and_summarize_exam(self):
        bank = json.loads((ROOT / 'eval/exam_bank.json').read_text(encoding='utf-8'))
        l2 = select_tasks(bank, suite='l2')
        self.assertEqual([t['id'] for t in l2], ['Q01', 'Q03', 'Q05', 'Q12'])
        self.assertEqual(len(select_tasks(bank, suite='l3')), 15)
        self.assertEqual([t['id'] for t in select_tasks(bank, task_ids=['Q02', 'Q14'])], ['Q02', 'Q14'])

        trials = [
            dict(task_id='Q01', repeat=1, domain_scenario='巡检', passed=True, hard_passed=True,
                 hard_errors=[], error_tags=[], model_calls=4, wall_seconds=95.0, demo_mp4='/tmp/a.mp4',
                 details={'landing': {'passed': True}, 'collision': {'collision': False, 'min_clearance_m': 0.85}},
                 transcript=[{'user': 'u', 'mid_turn_reports': [], 'final_answer': 'ok'}]),
            dict(task_id='Q05', repeat=1, domain_scenario='隐患', passed=False, hard_passed=False,
                 hard_errors=['forward_m=0.40 < 0.9'], error_tags=['motion_error'], model_calls=6, wall_seconds=120.0,
                 demo_mp4=None,
                 details={'landing': {'passed': True}, 'collision': {'collision': False, 'min_clearance_m': 0.62}},
                 transcript=[{'user': 'u', 'mid_turn_reports': ['mid'], 'final_answer': 'fail'}]),
        ]
        cv = dict(git_describe='v0.3.0', git_branch='main', git_short='abc1234', dirty=False)
        summary, md = summarize_exam('test-batch', 'l2', 1, trials, code_version=cv)
        self.assertEqual(summary['passed_trials'], 1)
        self.assertEqual(summary['zero_collision_rate'], 1.0)
        self.assertEqual(summary['error_distribution'], {'motion_error': 1})
        self.assertEqual(summary['code_version']['git_describe'], 'v0.3.0')
        self.assertIn('Q01', md)
        self.assertIn('v0.3.0', md)
        self.assertIn('motion_error', md)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / 'VERSION.json').write_text(json.dumps(cv), encoding='utf-8')
            self.assertEqual(read_code_version(d)['git_short'], 'abc1234')
