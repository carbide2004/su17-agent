"""PX4-relative motion bounds and clearance from the registered onboard depth image."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


MOVE_LIMIT_M = .50
SETPOINT_SPEED_MPS = .25
SETPOINT_LEAD_M = .16
SETPOINT_DECEL_MPS2 = .14
MAX_SPEED_MPS = .42
MAX_OVERSHOOT_M = .15
MAX_CROSS_TRACK_M = .16
MAX_YAW_OVERSHOOT_DEG = 7.
DEPTH_MAX_AGE_NS = 220_000_000
DEPTH_PERIOD_NS = 80_000_000
DEPTH_WAIT_NS = 750_000_000
DEPTH_MAX_SCAN_M = 2.
MAX_BAND_UNKNOWN = .001  # Of the pixels in one check band.
MAX_OUTSIDE_UNKNOWN = .05  # Of the pixels outside the bands whose rays can reach the path.


def angle(degrees):
    return (degrees + 180.) % 360. - 180.


def advance_move_setpoint(setpoint, target, measured, elapsed):
    delta = tuple(q - p for p, q in zip(setpoint, target))
    remaining = math.hypot(*delta)
    if not remaining:
        return target
    lead = sum((p - m) * d for p, m, d in zip(setpoint, measured, delta)) / remaining
    # The setpoint waited at the target while PX4 caught up in SITL. Keep it
    # closer to measured progress and slow down as the reference approaches.
    speed = min(SETPOINT_SPEED_MPS, math.sqrt(2. * SETPOINT_DECEL_MPS2 * remaining))
    step = min(speed * elapsed, max(0., SETPOINT_LEAD_M - lead))
    if remaining <= step:
        return target
    return tuple(p + d * (step / remaining) for p, d in zip(setpoint, delta))


def _path_mask(shape, focal, center, low, high, scan_z):
    """Pixels whose ray can meet the path. With no measured Z, a pixel can hide a surface at any
    positive axial distance, so its half-pixel bounds and the path must overlap on both axes at
    the same Z, not just at the two band depths."""
    intervals = []
    for size, f, c, lo, hi in zip(shape[::-1], focal, center, low, high):
        pixels = np.arange(size)
        near, far = np.zeros(size), np.full(size, scan_z)
        # A pixel edge yields slope * Z <= limit for each side of the path.
        for slope, limit in ((pixels - c - .5, f * hi), (c - pixels - .5, -f * lo)):
            positive, negative = slope > 0., slope < 0.
            far[positive] = np.minimum(far[positive], limit / slope[positive])
            near[negative] = np.maximum(near[negative], limit / slope[negative])
            if limit < 0.:
                far[slope == 0.] = 0.
        intervals.append((near, far))
    (near_x, far_x), (near_y, far_y) = intervals
    far = np.minimum(far_x[None, :], far_y[:, None])
    return (far > 0.) & (np.maximum(near_x[None, :], near_y[:, None]) <= far)


def forward_clear(depth, intrinsics, local_from_camera, position, target, *, exposure_position):
    # Cover the exposure-time body center and PX4's current estimate. Obstacles
    # beside the body, outside the camera view, are not checked here.
    points = np.asarray((position, target, exposure_position))
    ends = (points - local_from_camera[:3, 3]) @ local_from_camera[:3, :3]
    if not np.all(np.isfinite(ends)) or ends[1, 2] < -.15:
        return False, dict(reason='target outside forward view')
    min_scan_z = max(1.25, float(ends[:, 2].max()) + .45)
    low = ends[:, :2].min(axis=0) - [.32, .23]
    high = ends[:, :2].max(axis=0) + [.32, .23]
    fx, fy, cx, cy = (intrinsics[key] for key in ('fx', 'fy', 'cx', 'cy'))
    height, width = depth.shape
    if not (all(math.isfinite(x) for x in (fx, fy, cx, cy)) and fx > 0. and fy > 0.
            and 0 < cx < width - 1 and 0 < cy < height - 1):
        return False, dict(reason='invalid depth camera intrinsics')
    # Move the plane far enough to see the full band, never crop the band.
    # Round up to a centimeter to keep outward pixel rounding inside the image.
    fit_z = max(-fx * low[0] / cx, fx * high[0] / (width - 1 - cx),
                -fy * low[1] / cy, fy * high[1] / (height - 1 - cy))
    if not math.isfinite(fit_z) or min_scan_z > DEPTH_MAX_SCAN_M:
        return False, dict(reason='forward band beyond depth check range')
    scan_z = max(min_scan_z, (math.floor(min(fit_z, DEPTH_MAX_SCAN_M) * 100.) + 1) / 100.)
    scan_z = min(scan_z, DEPTH_MAX_SCAN_M)

    def bounds(z):
        return (math.floor(cx + fx * low[0] / z), math.floor(cy + fy * low[1] / z),
                math.ceil(cx + fx * high[0] / z), math.ceil(cy + fy * high[1] / z))

    x0, y0, x1, y1 = bounds(scan_z)
    check = dict(scan_z_m=scan_z, bounds_px=[x0, y0, x1, y1])
    if not (0 <= x0 < x1 < width and 0 <= y0 < y1 < height):
        return False, dict(check, reason='forward band outside depth image')
    bands = [('fit', (x0, y0, x1, y1), scan_z)]
    if scan_z > min_scan_z:
        old_x0, old_y0, old_x1, old_y1 = bounds(min_scan_z)
        # Also reject invalid or near returns in the original visible band;
        # its clipped intersection is never enough to grant clearance.
        visible = (max(0, old_x0), max(0, old_y0), min(width - 1, old_x1), min(height - 1, old_y1))
        bands.append(('original_visible', visible, min_scan_z))

    # Keep the whole-image count separate; the checked regions can overlap.
    unknown_mask = ~np.isfinite(depth) | (depth <= 0.)
    check.update(image_unknown_pixels=int(np.count_nonzero(unknown_mask)), image_total_pixels=int(depth.size), bands={})
    failure = None
    outside = np.ones_like(unknown_mask)
    for name, (left, top, right, bottom), threshold in bands:
        stats = dict(scan_z_m=threshold, bounds_px=None, unknown_pixels=0, total_pixels=0)
        check['bands'][name] = stats
        if left > right or top > bottom:
            continue
        region = np.s_[top:bottom + 1, left:right + 1]
        unknown = unknown_mask[region]
        count = int(np.count_nonzero(unknown))
        stats.update(bounds_px=[left, top, right, bottom], unknown_pixels=count, total_pixels=int(unknown.size))
        outside[region] = False
        if count:
            row, col = divmod(int(np.argmax(unknown)), unknown.shape[1])
            x, y = left + col, top + row
            stats.update(first_unknown_px=[x, y], first_unknown_on_image_edge=x in (0, width - 1) or y in (0, height - 1),
                         first_unknown_on_band_edge=x in (left, right) or y in (top, bottom))
        if failure is not None:
            continue
        known = depth[region][~unknown]
        if count > MAX_BAND_UNKNOWN * unknown.size:
            failure = dict(reason='unknown pixels in forward band', band=name, unknown_pixels=count)
        elif np.any(known <= threshold):
            failure = dict(reason='near return in forward band', band=name, nearest_m=float(known.min()))
    if failure is not None:
        return False, dict(check, **failure)

    # A nearer surface can project outside the farther band's pixel bounds.
    nearby_y, nearby_x = np.nonzero(~unknown_mask & (depth <= scan_z))
    near_z = depth[nearby_y, nearby_x]
    near_x, near_y = (nearby_x - cx) / fx * near_z, (nearby_y - cy) / fy * near_z
    inside = (low[0] <= near_x) & (near_x <= high[0]) & (low[1] <= near_y) & (near_y <= high[1])
    if np.any(inside):
        return False, dict(check, reason='near return intersects forward path', nearest_m=float(near_z[inside].min()))
    if np.any(outside & unknown_mask):
        outside &= _path_mask(depth.shape, (fx, fy), (cx, cy), low, high, scan_z)
    rows, cols = np.nonzero(outside & unknown_mask)
    if rows.size:
        total = np.count_nonzero(outside)
        check['outside'] = dict(unknown_pixels=int(rows.size), total_pixels=int(total),
                                first_unknown_px=[int(cols[0]), int(rows[0])])
        if rows.size > MAX_OUTSIDE_UNKNOWN * total:
            return False, dict(check, reason='unknown pixels intersect forward path', unknown_pixels=int(rows.size))
    return True, dict(check, reason='clear')


@dataclass
class Motion:
    started_ns: int
    start: object
    target_position: tuple[float, float, float] | None
    target_yaw: float
    needs_depth: bool = False
    needs_range: str | None = None  # 'up' or 'down'.
    commanded: bool = False  # Whether any setpoint was sent toward the target.
    last_position_stamp: int = -1
    last_attitude_stamp: int = -1
    peak_speed_mps: float = 0.
    peak_overshoot_m: float = 0.
    peak_cross_track_m: float = 0.
    peak_yaw_overshoot_deg: float = 0.

    def sample(self, feedback):
        if feedback.position_stamp > self.last_position_stamp:
            self.last_position_stamp = feedback.position_stamp
            self.peak_speed_mps = max(self.peak_speed_mps, math.hypot(*feedback.velocity))
            if self.target_position is not None:
                delta = tuple(q - p for p, q in zip(self.start.position, self.target_position))
                travelled = tuple(q - p for p, q in zip(self.start.position, feedback.position))
                length = math.hypot(*delta)
                if length:
                    along = sum(p * q for p, q in zip(delta, travelled)) / length
                    self.peak_overshoot_m = max(self.peak_overshoot_m, along - length)
                    cross = math.hypot(*(p - along / length * q for p, q in zip(travelled, delta)))
                    self.peak_cross_track_m = max(self.peak_cross_track_m, cross)
        if feedback.attitude_stamp > self.last_attitude_stamp:
            self.last_attitude_stamp = feedback.attitude_stamp
            delta = angle(self.target_yaw - self.start.yaw_deg)
            travelled = angle(feedback.yaw_deg - self.start.yaw_deg)
            overshoot = math.copysign(1., delta) * travelled - abs(delta) if delta else abs(travelled)
            self.peak_yaw_overshoot_deg = max(self.peak_yaw_overshoot_deg, overshoot)

    def receipt(self, feedback):
        return dict(started_ns=self.started_ns, commanded=self.commanded, start_position_m=self.start.position,
                    target_position_m=self.target_position, end_position_m=feedback.position if feedback else None,
                    start_yaw_deg=self.start.yaw_deg, target_yaw_deg=self.target_yaw,
                    end_yaw_deg=feedback.yaw_deg if feedback else None,
                    peak_speed_mps=self.peak_speed_mps, peak_overshoot_m=self.peak_overshoot_m,
                    peak_cross_track_m=self.peak_cross_track_m,
                    peak_yaw_overshoot_deg=self.peak_yaw_overshoot_deg)
