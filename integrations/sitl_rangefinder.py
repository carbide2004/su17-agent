"""Upward and downward single-point laser rangefinders, one PhysX raycast each, and the vertical check.

They see colliders, which can differ from the rendered surfaces, and only along one line.
Nothing beside that line is checked, including above and below the rotors.
"""
from __future__ import annotations

import math

import numpy as np

# Nominal for a small ToF module. Not measured on a device.
RANGE_MIN_M, RANGE_MAX_M = .1, 12.
RANGE_SIGMA_M = .03
# Assumed mounts in body FLU: above and behind the D435i, and under the body. Not measured on an SU17.
ORIGIN_IN_BODY_M = dict(up=(-.05, 0., .215), down=(0., 0., -.10))
AXIS_IN_BODY = dict(up=(0., 0., 1.), down=(0., 0., -1.))

RANGE_PERIOD_NS = 80_000_000
RANGE_MAX_AGE_NS = 220_000_000
# Beyond the remaining travel, from the sensor. The legs reach about 0.04 m below the lower one.
MARGIN_M = dict(up=.50, down=.60)


def vertical_clear(side, range_m, upright, travel_m):
    """`upright` is the vertical part of the beam direction. A missing reading is never clearance."""
    check = dict(sensor=side + '_rangefinder')
    if not math.isfinite(range_m):
        return False, dict(check, reason=f'no {side}ward range reading')
    clearance = range_m * upright
    check['nearest_m'] = float(clearance)
    if clearance <= travel_m + MARGIN_M[side]:
        return False, dict(check, reason=f'surface too close {"above" if side == "up" else "below"}')
    return True, dict(check, reason='clear')


class Rangefinder:
    def __init__(self, body_path, side, *, cast=None, seed=12):
        self.side = side
        self.aircraft = body_path.rsplit('/', 1)[0] + '/'
        self.random = np.random.default_rng(seed)
        if cast is None:
            from omni.physx import get_physx_scene_query_interface
            cast = get_physx_scene_query_interface().raycast_closest
        self.cast = cast

    def measure(self, position, attitude_xyzw):
        """Cast along the body axis from the simulated pose, and return only a distance, or NaN."""
        from scipy.spatial.transform import Rotation

        rotation = Rotation.from_quat(attitude_xyzw)
        origin = np.asarray(position, dtype=float) + rotation.apply(ORIGIN_IN_BODY_M[self.side])
        axis = rotation.apply(AXIS_IN_BODY[self.side])
        hit = self.cast(tuple(map(float, origin)), tuple(map(float, axis)), RANGE_MAX_M)
        if not hit['hit'] or str(hit.get('rigidBody', '')).startswith(self.aircraft):
            return math.nan
        distance = hit['distance'] + self.random.normal(0., RANGE_SIGMA_M)
        return float(distance) if distance >= RANGE_MIN_M else math.nan
