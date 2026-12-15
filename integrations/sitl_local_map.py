"""Rolling occupancy map around the aircraft, in PX4 local NED, built from posed depth images.

It remembers surfaces that have left the camera view. A forward path needs no mapped surface in it, and every
part the camera can see must be seen through in the newest image. Require evidence across both sides and the center of the rotor path.
This is a coverage gate, not proof that every blind voxel is empty.
"""
from __future__ import annotations

import math

import numpy as np

VOXEL_M = .10
SHAPE = 72, 72, 44  # 7.2 x 7.2 x 4.4 m
SHIFT_M = .8  # Recenter when the aircraft is this far from the middle.
RANGE_M = 4.5
STRIDE = 4  # Depth pixels per sample. At RANGE_M this is 2 cm, well under a voxel.
HIT, MISS, TOP = 4, 1, 12  # Evidence per frame, and its limit.
# Swept along the path, compared with voxel centers: aircraft, half a voxel, and pose error.
HALF_WIDTH_M, HALF_HEIGHT_M = .50, .30
AHEAD_M = .60  # Beyond the target: rotor reach, overshoot, and a voxel.
MAX_UNCONFIRMED = .05  # Of the path voxels in view.
ROTOR_RADIUS_M = .28
# Minimum observed-free fraction per longitudinal strip, excluding the current body.
# The elevated forward camera cannot see the entire lower near field.
MIN_STRIP_FREE = .25
OBSTACLE_DEPTH_M = .30  # Occupied path voxels this far beyond the nearest one are reported as the obstacle.


class LocalMap:
    def __init__(self):
        self.clear()

    def clear(self):
        self.corner = None  # Integer voxel index of cell (0, 0, 0).
        self.score = np.zeros(SHAPE, dtype=np.int8)  # >0 occupied, <0 seen free, 0 never seen.
        self.visible = self.through = np.zeros(SHAPE, dtype=bool)  # In the newest image.

    def recenter(self, position):
        middle = np.floor(np.asarray(position) / VOXEL_M).astype(int) - np.array(SHAPE) // 2
        if self.corner is None:
            self.corner = middle
            return
        move = middle - self.corner
        if np.max(np.abs(move)) * VOXEL_M < SHIFT_M:
            return
        shifted = np.zeros_like(self.score)
        source, target = [], []
        for m, n in zip(move, SHAPE):
            source.append(slice(max(0, m), max(0, min(n, n + m))))
            target.append(slice(max(0, -m), max(0, min(n, n - m))))
        shifted[tuple(target)] = self.score[tuple(source)]
        self.score, self.corner = shifted, middle

    def integrate(self, depth, intrinsics, local_from_camera, position):
        """One depth image (camera Z, NaN where missing) at its own exposure pose."""
        self.recenter(position)
        fx, fy, cx, cy = (intrinsics[k] for k in ('fx', 'fy', 'cx', 'cy'))
        rotation, origin = local_from_camera[:3, :3], local_from_camera[:3, 3]
        half = STRIDE // 2
        z = depth[half::STRIDE, half::STRIDE]
        v, u = np.mgrid[half:depth.shape[0]:STRIDE, half:depth.shape[1]:STRIDE]
        known = np.isfinite(z) & (z > 0.)
        near = known & (z <= RANGE_M)
        points = np.stack([(u[near] - cx) / fx * z[near], (v[near] - cy) / fy * z[near], z[near]], axis=-1)
        cells = np.floor((points @ rotation.T + origin) / VOXEL_M).astype(int) - self.corner
        cells = cells[np.all((cells >= 0) & (cells < SHAPE), axis=1)]
        hit = np.zeros(SHAPE, dtype=bool)
        hit[tuple(cells.T)] = True

        # A cell is seen through when the surface behind its center is farther than its far corner.
        axes = [(np.arange(n) + c + .5) * VOXEL_M for n, c in zip(SHAPE, self.corner)]
        centers = [a.reshape([-1 if i == k else 1 for k in range(3)]) - origin[i] for i, a in enumerate(axes)]
        camera = [sum(rotation[i, k] * centers[i] for i in range(3)) for k in range(3)]
        depth_at = camera[2]
        ahead = (depth_at > .05) & (depth_at < RANGE_M)
        with np.errstate(divide='ignore', invalid='ignore'):
            col = np.where(ahead, camera[0] / depth_at * fx + cx, -1.)
            row = np.where(ahead, camera[1] / depth_at * fy + cy, -1.)
        col, row = np.rint((col - half) / STRIDE).astype(int), np.rint((row - half) / STRIDE).astype(int)
        inside = ahead & (col >= 0) & (col < z.shape[1]) & (row >= 0) & (row < z.shape[0])
        through = np.zeros(SHAPE, dtype=bool)
        measured = np.where(known, z, -1.)[row[inside], col[inside]]
        through[inside] = measured > depth_at[inside] + VOXEL_M * math.sqrt(3) / 2
        through &= ~hit
        self.visible, self.through = inside, through
        score = self.score.astype(np.int16)
        score[hit] = np.maximum(score[hit], 0) + HIT
        score[through] -= MISS
        self.score = np.clip(score, -TOP, TOP).astype(np.int8)

    def path(self, position, start, target):
        """Voxels swept by the aircraft, with their distance along the path and to its right."""
        # The direction is that of the whole move. Near the target, position to target is only noise.
        ahead = np.subtract(target, start)[:2]
        ahead = ahead / np.linalg.norm(ahead)
        length = max(0., float(np.subtract(target, position)[:2] @ ahead))
        axes = [(np.arange(n) + c + .5) * VOXEL_M for n, c in zip(SHAPE, self.corner)]
        x, y, z = (a.reshape([-1 if i == k else 1 for k in range(3)]) for i, a in enumerate(axes))
        dx, dy = x - position[0], y - position[1]
        along, right = dx * ahead[0] + dy * ahead[1], dy * ahead[0] - dx * ahead[1]
        low, high = min(position[2], target[2]), max(position[2], target[2])
        inside = ((along >= 0.) & (along <= length + AHEAD_M) & (np.abs(right) <= HALF_WIDTH_M)
                  & (z >= low - HALF_HEIGHT_M) & (z <= high + HALF_HEIGHT_M))
        return inside, np.broadcast_to(along, SHAPE), np.broadcast_to(right, SHAPE)

    def forward_clear(self, position, start, target):
        """Positions are PX4 local NED, x north and y east, so `right` is right of the heading."""
        if self.corner is None or math.dist(start[:2], target[:2]) < 1e-3:
            return False, dict(reason='no forward path to check')
        inside, along, right = self.path(position, start, target)
        occupied = inside & (self.score > 0)
        seen = inside & self.visible
        unconfirmed = int(np.count_nonzero(seen & ~self.through & ~occupied))
        check = dict(occupied=int(np.count_nonzero(occupied)), unconfirmed=unconfirmed,
                     visible=int(np.count_nonzero(seen)),
                     unseen=int(np.count_nonzero(inside & (self.score == 0))), total=int(np.count_nonzero(inside)))
        if check['occupied']:
            nearest = float(along[occupied].min())
            side = float(np.median(right[occupied]))
            where = 'left' if side < -.15 else 'right' if side > .15 else 'center'
            # The nearest part only, so the box shows what blocked the move, not everything behind it.
            cells = np.argwhere(occupied & (along <= nearest + OBSTACLE_DEPTH_M)) + self.corner
            box = [(cells.min(axis=0) * VOXEL_M).tolist(), ((cells.max(axis=0) + 1) * VOXEL_M).tolist()]
            return False, dict(check, reason=f'mapped obstacle {nearest:.2f} m ahead, {where}', nearest_m=nearest,
                               right_m=side, obstacle_box_m=box)
        if not check['visible'] or unconfirmed > MAX_UNCONFIRMED * check['visible']:
            return False, dict(check, reason='path ahead not confirmed by depth')
        # Count history as evidence, but not an isolated sliver of fresh depth.
        core = inside & (along >= ROTOR_RADIUS_M) & (np.abs(right) <= ROTOR_RADIUS_M)
        lateral = right[core]
        bands = np.digitize(lateral, (-.10, .10))
        totals = np.bincount(bands, minlength=3)
        free = np.bincount(bands[self.score[core] < 0], minlength=3)
        fresh = np.bincount(bands[self.through[core] & self.visible[core]], minlength=3)
        check['free_by_strip'] = free.tolist()
        if (np.any(totals == 0) or np.any(free < MIN_STRIP_FREE * totals)
                or np.any(fresh < 2)):
            return False, dict(check, reason='insufficient depth coverage across rotor path')
        return True, dict(check, reason='clear')
