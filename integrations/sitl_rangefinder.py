"""An upward single-point laser rangefinder made of one PhysX raycast, and the climb check that uses it.

It sees colliders, which can differ from the rendered surfaces, and only along one line.
Nothing beside that line is checked, including above the rotors.
"""
from __future__ import annotations

import math

import numpy as np

# Nominal for a small ToF module. Not measured on a device.
RANGE_MIN_M, RANGE_MAX_M = .1, 12.
RANGE_SIGMA_M = .03
# Assumed mount in body FLU: above and behind the D435i. Not a measured SU17 mount.
ORIGIN_IN_BODY_M = (-.05, 0., .215)

RANGE_PERIOD_NS = 80_000_000
RANGE_MAX_AGE_NS = 220_000_000
CLIMB_MARGIN_M = .50


def overhead_clear(range_m, upright, up_m):
    """`upright` is the vertical part of the beam direction. A missing reading is never clearance."""
    check = dict(sensor='up_rangefinder')
    if not math.isfinite(range_m):
        return False, dict(check, reason='no upward range reading')
    clearance = range_m * upright
    check['nearest_m'] = float(clearance)
    if clearance <= up_m + CLIMB_MARGIN_M:
        return False, dict(check, reason='surface above the climb path')
    return True, dict(check, reason='clear')


class UpRangefinder:
    def __init__(self, body_path, *, cast=None, seed=12):
        self.aircraft = body_path.rsplit('/', 1)[0] + '/'
        self.random = np.random.default_rng(seed)
        if cast is None:
            from omni.physx import get_physx_scene_query_interface
            cast = get_physx_scene_query_interface().raycast_closest
        self.cast = cast

    def measure(self, position, attitude_xyzw):
        """Cast along body up from the simulated pose, and return only a distance, or NaN."""
        from scipy.spatial.transform import Rotation

        rotation = Rotation.from_quat(attitude_xyzw)
        origin = np.asarray(position, dtype=float) + rotation.apply(ORIGIN_IN_BODY_M)
        hit = self.cast(tuple(map(float, origin)), tuple(map(float, rotation.apply((0., 0., 1.)))), RANGE_MAX_M)
        if not hit['hit'] or str(hit.get('rigidBody', '')).startswith(self.aircraft):
            return math.nan
        distance = hit['distance'] + self.random.normal(0., RANGE_SIGMA_M)
        return float(distance) if distance >= RANGE_MIN_M else math.nan
