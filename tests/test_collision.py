import csv
import json
from pathlib import Path
import tempfile
import unittest

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'integrations') not in sys.path:
    sys.path.insert(0, str(ROOT / 'integrations'))

from check_collision import check_trajectory, cylinder_aabb_clearance, load_obstacles


class CollisionCheckTests(unittest.TestCase):
    def test_cylinder_aabb_clearance_math(self):
        box_min, box_max = [1.0, -1.0, 0.0], [2.0, 1.0, 2.0]
        # Outside by 0.5 m horizontally, radius 0.28 -> clearance = +0.22 m
        clr, cdist = cylinder_aabb_clearance(0.5, 0.0, 1.0, box_min, box_max, 0.28, 0.12)
        self.assertAlmostEqual(cdist, 0.5, places=6)
        self.assertAlmostEqual(clr, 0.22, places=6)
        # Touching/penetrating by 0.08 m horizontally (center 0.20 m from face, radius 0.28)
        clr2, cdist2 = cylinder_aabb_clearance(0.8, 0.0, 1.0, box_min, box_max, 0.28, 0.12)
        self.assertAlmostEqual(cdist2, 0.2, places=6)
        self.assertAlmostEqual(clr2, -0.08, places=6)
        # Directly above the box by 0.30 m (half_z=0.12 -> vertical clearance +0.18 m)
        clr3, _ = cylinder_aabb_clearance(1.5, 0.0, 2.3, box_min, box_max, 0.28, 0.12)
        self.assertAlmostEqual(clr3, 0.18, places=6)

    def test_check_trajectory_detects_hit_and_loads_scene_ground_truth(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            gt = d / 'scene-ground-truth.json'
            gt.write_text(json.dumps({
                'items': [{
                    'id': 'cone_1',
                    'prim_path': '/World/Su17EnrichedScene/cone_1',
                    'label_zh': '测试障碍锥',
                    'world_min_m': [0.0, 0.0, 0.0],
                    'world_max_m': [1.0, 1.0, 2.0],
                }]
            }), encoding='utf-8')
            poses = d / 'poses.csv'
            with poses.open('w', encoding='utf-8', newline='') as f:
                w = csv.writer(f)
                w.writerow(['stamp_ns', 'sim_s', 'wall_monotonic_ns', 'x_m', 'y_m', 'z_m',
                            'qx', 'qy', 'qz', 'qw', 'armed', 'mode'])
                w.writerow([1, 1.0, 1, -2.0, 0.5, 1.5, 0, 0, 0, 1, 1, 'airborne_hold'])
                w.writerow([2, 2.0, 2, -0.15, 0.5, 1.5, 0, 0, 0, 1, 1, 'moving'])  # collides!
                w.writerow([3, 3.0, 3, -0.5, 0.5, 0.1, 0, 0, 0, 1, 0, 'stopped'])  # grounded, ignored
            obs = load_obstacles(None, gt)
            self.assertEqual(len(obs), 1)
            rep = check_trajectory(poses, obs)
            self.assertTrue(rep['collision'])
            self.assertEqual(rep['collision_rows'], 1)
            self.assertEqual(rep['collision_intervals'][0]['obstacle_label'], 'cone_1:测试障碍锥')
            self.assertAlmostEqual(rep['nearest']['clearance_m'], -0.12, places=3)
