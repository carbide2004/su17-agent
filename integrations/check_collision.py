"""Offline trajectory collision checker against base warehouse USD AABBs and optional scene ground truth.

Usage:
  python -B integrations/check_collision.py --poses ../exports/su17-agent-p14/poses.csv
  python -B integrations/check_collision.py --poses ../exports/su17-agent-a800-rich-demo/poses.csv \
      --scene-gt ../exports/su17-agent-a800-rich-demo/scene-ground-truth.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys


DEFAULT_BASE = Path(__file__).resolve().parents[1] / 'scenes' / 'warehouse_base_obstacles.json'
# Pegasus Iris physical envelope (propeller tip radius ~0.28 m, body+D435i half-height ~0.12 m).
DEFAULT_DRONE_RADIUS_XY = 0.28
DEFAULT_DRONE_HALF_Z = 0.12
DEFAULT_AIRBORNE_MIN_Z = 0.25


def cylinder_aabb_clearance(
    x: float,
    y: float,
    z: float,
    aabb_min: list[float],
    aabb_max: list[float],
    radius_xy: float,
    half_z: float,
) -> tuple[float, float]:
    """Return (signed_clearance_m, center_surface_dist_m) for a vertical cylinder vs an AABB.

    signed_clearance_m <= 0 means the drone envelope intersects or touches the AABB.
    """
    dx = max(aabb_min[0] - x, 0.0, x - aabb_max[0])
    dy = max(aabb_min[1] - y, 0.0, y - aabb_max[1])
    dz = max(aabb_min[2] - z, 0.0, z - aabb_max[2])
    d_xy = math.hypot(dx, dy)
    center_dist = math.hypot(d_xy, dz)
    if d_xy <= radius_xy and dz <= half_z:
        penetration = min(radius_xy - d_xy, half_z - dz)
        return -penetration, center_dist
    return math.hypot(max(d_xy - radius_xy, 0.0), max(dz - half_z, 0.0)), center_dist


def load_obstacles(base_path: Path | None, scene_gt_path: Path | None) -> list[dict]:
    obstacles: list[dict] = []
    if base_path is not None and base_path.is_file():
        data = json.loads(base_path.read_text(encoding='utf-8'))
        for o in data.get('obstacles', []):
            obstacles.append(dict(id=o['id'], label=o.get('label', o['id']),
                                  source='base', aabb_min=o['aabb_min'], aabb_max=o['aabb_max']))
    if scene_gt_path is not None and scene_gt_path.is_file():
        gt = json.loads(scene_gt_path.read_text(encoding='utf-8'))
        for item in gt.get('items', []):
            mn = item.get('world_min_m') or item.get('aabb_min')
            mx = item.get('world_max_m') or item.get('aabb_max')
            if mn and mx:
                label = item.get('label_zh') or f"{item.get('id', 'prop')} ({item.get('category', 'prop')})"
                obstacles.append(dict(id=item.get('prim_path', item.get('id', 'prop')),
                                      label=f"{item.get('id', 'prop')}:{label}",
                                      source='scene_gt', aabb_min=mn, aabb_max=mx))
        for rack in gt.get('racks', []):
            mn = rack.get('world_min_m') or rack.get('aabb_min')
            mx = rack.get('world_max_m') or rack.get('aabb_max')
            if mn and mx:
                obstacles.append(dict(id=rack.get('prim_path', rack.get('id', 'rack')),
                                      label=f"rack:{rack.get('id', 'rack')}",
                                      source='scene_gt', aabb_min=mn, aabb_max=mx))
    for obs in obstacles:
        lo, hi = obs['aabb_min'], obs['aabb_max']
        if (len(lo) != 3 or len(hi) != 3 or not all(math.isfinite(v) for v in (*lo, *hi))
                or any(a > b for a, b in zip(lo, hi))):
            raise ValueError('invalid obstacle bounds')
    return obstacles


def check_trajectory(
    poses_path: Path,
    obstacles: list[dict],
    *,
    radius_xy: float = DEFAULT_DRONE_RADIUS_XY,
    half_z: float = DEFAULT_DRONE_HALF_Z,
    airborne_min_z: float = DEFAULT_AIRBORNE_MIN_Z,
) -> dict:
    with poses_path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))

    best = None
    collision_samples = []
    checked = 0
    for row in rows:
        x, y, z = float(row['x_m']), float(row['y_m']), float(row['z_m'])
        sim_s = float(row['sim_s'])
        armed = int(row['armed'])
        if armed not in (0, 1) or not all(map(math.isfinite, (x, y, z, sim_s))):
            raise ValueError('Invalid trajectory sample')
        mode = row.get('mode', '')
        if z < airborne_min_z or armed == 0:
            continue
        checked += 1
        row_min_clr = float('inf')
        row_best = None
        for obs in obstacles:
            clr, cdist = cylinder_aabb_clearance(x, y, z, obs['aabb_min'], obs['aabb_max'], radius_xy, half_z)
            if clr < row_min_clr:
                row_min_clr = clr
                row_best = (clr, cdist, obs)
        if row_best is None:
            continue
        clr, cdist, obs = row_best
        rec = dict(
            sim_s=round(sim_s, 3),
            mode=mode,
            pose_m=[round(x, 3), round(y, 3), round(z, 3)],
            clearance_m=round(clr, 4),
            center_dist_m=round(cdist, 4),
            obstacle_label=obs['label'],
            obstacle_id=obs['id'],
            obstacle_source=obs['source'],
        )
        if best is None or clr < best['clearance_m']:
            best = rec
        if clr <= 0.0:
            collision_samples.append(rec)

    # Group contiguous collision intervals by obstacle label (gap <= 0.5 sim s)
    intervals = []
    for sample in collision_samples:
        if (intervals and intervals[-1]['obstacle_label'] == sample['obstacle_label']
                and sample['sim_s'] - intervals[-1]['end_sim_s'] <= 0.5):
            iv = intervals[-1]
            iv['end_sim_s'] = sample['sim_s']
            iv['samples'] += 1
            if sample['clearance_m'] < iv['min_clearance_m']:
                iv['min_clearance_m'] = sample['clearance_m']
                iv['worst_sim_s'] = sample['sim_s']
                iv['worst_pose_m'] = sample['pose_m']
        else:
            intervals.append(dict(
                obstacle_label=sample['obstacle_label'],
                obstacle_id=sample['obstacle_id'],
                start_sim_s=sample['sim_s'],
                end_sim_s=sample['sim_s'],
                worst_sim_s=sample['sim_s'],
                worst_pose_m=sample['pose_m'],
                min_clearance_m=sample['clearance_m'],
                samples=1,
            ))

    return dict(
        poses_path=str(poses_path),
        total_rows=len(rows),
        checked_airborne_rows=checked,
        obstacle_count=len(obstacles),
        drone_envelope=dict(radius_xy_m=radius_xy, half_z_m=half_z),
        collision=bool(collision_samples) if best is not None else None,
        status='COLLISION' if collision_samples else ('CLEAR' if best is not None else 'UNVERIFIED'),
        collision_rows=len(collision_samples),
        collision_intervals=intervals,
        nearest=best,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--poses', type=Path, required=True, help='Path to poses.csv')
    p.add_argument('--base-obstacles', type=Path, default=DEFAULT_BASE)
    p.add_argument('--scene-gt', type=Path, default=None, help='Optional scene-ground-truth.json')
    p.add_argument('--drone-radius-xy', type=float, default=DEFAULT_DRONE_RADIUS_XY)
    p.add_argument('--drone-half-z', type=float, default=DEFAULT_DRONE_HALF_Z)
    p.add_argument('--airborne-min-z', type=float, default=DEFAULT_AIRBORNE_MIN_Z)
    p.add_argument('--json', dest='json_out', type=Path, default=None, help='Write JSON report to this path')
    args = p.parse_args()

    scene_gt = args.scene_gt
    if scene_gt is None:
        candidate = args.poses.parent / 'scene-ground-truth.json'
        if candidate.is_file():
            scene_gt = candidate
    if not args.base_obstacles.is_file() or (scene_gt is not None and not scene_gt.is_file()):
        p.error('required obstacle file missing')
    obstacles = load_obstacles(args.base_obstacles, scene_gt)
    report = check_trajectory(
        args.poses, obstacles,
        radius_xy=args.drone_radius_xy, half_z=args.drone_half_z, airborne_min_z=args.airborne_min_z,
    )
    if args.json_out:
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    status = report['status']
    near = report['nearest']
    if near:
        print(f"[{status}] {args.poses.parent.name}: min_clearance={near['clearance_m']:+.3f} m "
              f"(center_dist={near['center_dist_m']:.3f} m) at sim_s={near['sim_s']:.2f} "
              f"pose={near['pose_m']} nearest={near['obstacle_label']} "
              f"(checked={report['checked_airborne_rows']} rows, {report['obstacle_count']} obstacles)")
    else:
        print(f"[{status}] {args.poses.parent.name}: no valid airborne comparisons")
    for iv in report['collision_intervals']:
        print(f"  HIT {iv['obstacle_label']}: sim_s=[{iv['start_sim_s']:.2f}, {iv['end_sim_s']:.2f}] "
              f"({iv['samples']} rows), worst={iv['min_clearance_m']:+.3f} m at sim_s={iv['worst_sim_s']:.2f} "
              f"pose={iv['worst_pose_m']}")
    raise SystemExit({'CLEAR': 0, 'COLLISION': 2, 'UNVERIFIED': 3}[status])


if __name__ == '__main__':
    main()
