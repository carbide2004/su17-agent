"""Upward and downward multi-zone ToF rangefinders (PhysX raycast footprint) and vertical clearance check.

Each vertical sensor casts a rotor-footprint array (center + inner/outer perimeter rings covering the
aircraft horizontal radius) along the body vertical axis and returns the nearest external surface
distance, protecting against overhanging beams, shelf edges, and pallet corners above or below the rotors.
"""
from __future__ import annotations

import math

import numpy as np

# Nominal for a compact multi-zone ToF module (e.g. VL53L8CX). Not measured on a physical SU17.
RANGE_MIN_M, RANGE_MAX_M = .1, 12.
RANGE_SIGMA_M = .03
# Assumed mounts in body FLU: above and behind the D435i, and under the body. Not measured on an SU17.
ORIGIN_IN_BODY_M = dict(up=(-.05, 0., .215), down=(0., 0., -.10))
AXIS_IN_BODY = dict(up=(0., 0., 1.), down=(0., 0., -1.))
# Rotor-disc horizontal coverage (radius 0.36 m > 0.28 m Iris prop tips + lateral hover sway margin).
FOOTPRINT_RINGS_M = ((.18, 4), (.36, 8))

RANGE_PERIOD_NS = 80_000_000
RANGE_MAX_AGE_NS = 220_000_000
# Beyond the remaining travel, from the sensor. The legs reach about 0.04 m below the lower one.
MARGIN_M = dict(up=.50, down=.60)


def footprint_origins_in_body(side: str) -> tuple[tuple[float, float, float], ...]:
    """Body-FLU ray origins covering the sensor center plus the full rotor horizontal footprint."""
    cx, cy, cz = ORIGIN_IN_BODY_M[side]
    origins: list[tuple[float, float, float]] = [(cx, cy, cz)]
    for radius, count in FOOTPRINT_RINGS_M:
        for i in range(count):
            theta = 2. * math.pi * i / count
            origins.append((radius * math.cos(theta), radius * math.sin(theta), cz))
    return tuple(origins)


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
        self.origins_in_body = footprint_origins_in_body(side)
        self.random = np.random.default_rng(seed)
        if cast is None:
            from omni.physx import get_physx_scene_query_interface
            cast = get_physx_scene_query_interface().raycast_closest
        self.cast = cast

    def landing_check(self, position, attitude_xyzw, height_m):
        """SITL only: compare the downward footprint with PX4 height above takeoff.

        The final descent is not a climb command: the floor must be present at the
        expected distance. Sample the surrounding pad as well as the rotor disc
        to reserve room for drift during the handoff to PX4 land.
        """
        from scipy.spatial.transform import Rotation

        if self.side != 'down' or not math.isfinite(height_m) or height_m < .25:
            return dict(clear=False, reason='invalid landing height')
        rotation = Rotation.from_quat(attitude_xyzw)
        axis = tuple(map(float, rotation.apply(AXIS_IN_BODY['down'])))
        if -axis[2] < .995:
            return dict(clear=False, reason='not level for landing')
        offsets = list(self.origins_in_body)
        for radius, count in ((.60, 24), (.90, 36)):
            for i in range(count):
                theta = 2 * math.pi * i / count
                offsets.append((radius * math.cos(theta), radius * math.sin(theta), ORIGIN_IN_BODY_M['down'][2]))
        heights = []
        for offset in offsets:
            delta = rotation.apply(offset)
            origin = tuple(map(float, np.asarray(position) + delta))
            hit = self.cast(origin, axis, RANGE_MAX_M)
            if not hit['hit'] or str(hit.get('rigidBody', '')).startswith(self.aircraft):
                return dict(clear=False, reason='incomplete landing footprint')
            distance = float(hit['distance'])
            if not math.isfinite(distance) or not RANGE_MIN_M <= distance <= RANGE_MAX_M:
                return dict(clear=False, reason='invalid downward range')
            heights.append(-axis[2] * distance - float(delta[2]))
        # Common sensor bias and estimator drift affect absolute height; a step
        # across the footprint remains detectable independently of that bias.
        nearest, farthest = min(heights), max(heights)
        clear = (farthest - nearest <= .10 and nearest >= height_m - .15 and farthest <= height_m + .20)
        return dict(clear=clear, reason='clear' if clear else 'uneven or elevated landing surface',
                    height_m=height_m, nearest_m=nearest, farthest_m=farthest, rays=len(heights))

    def measure(self, position, attitude_xyzw):
        """Cast the rotor-footprint ray array along the body vertical axis and return nearest distance, or NaN."""
        from scipy.spatial.transform import Rotation

        rotation = Rotation.from_quat(attitude_xyzw)
        pos = np.asarray(position, dtype=float)
        axis = tuple(map(float, rotation.apply(AXIS_IN_BODY[self.side])))
        nearest = None
        for offset in self.origins_in_body:
            origin = pos + rotation.apply(offset)
            hit = self.cast(tuple(map(float, origin)), axis, RANGE_MAX_M)
            if not hit['hit'] or str(hit.get('rigidBody', '')).startswith(self.aircraft):
                continue
            raw_distance = float(hit['distance'])
            if not math.isfinite(raw_distance) or raw_distance < RANGE_MIN_M:
                # An external surface inside the sensor deadband must fail closed immediately.
                return math.nan
            if nearest is None or raw_distance < nearest:
                nearest = raw_distance
        if nearest is None:
            return math.nan
        distance = nearest + float(self.random.normal(0., RANGE_SIGMA_M))
        return float(distance) if distance >= RANGE_MIN_M else math.nan
