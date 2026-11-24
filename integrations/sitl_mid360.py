"""A nominal Livox Mid-360 made of PhysX raycasts, and the overhead clearance check that uses it.

The scan is an instant snapshot with an even non-repeating pattern. It is not Livox's own
rosette, and has no motion distortion, reflectivity or multiple returns. It sees colliders,
which can differ from the rendered surfaces.
"""
from __future__ import annotations

import math

import numpy as np

# Livox's published figures: FOV, 10 Hz, 40 m at 10% reflectivity, 0.1 m blind zone, 2 cm at 10 m.
ELEVATION_MIN_DEG, ELEVATION_MAX_DEG = -7., 52.
RANGE_MIN_M, RANGE_MAX_M = .1, 40.
RANGE_SIGMA_M = .02
# The real sensor returns 20000 points per 10 Hz frame. Raycasts run one by one in Python.
RAYS_PER_SCAN = 4000
# Assumed mount in body FLU: above and behind the D435i. Not a measured SU17 mount.
BASE_IN_BODY_M = (-.05, 0., .215)
ORIGIN_ABOVE_BASE_M = .047  # Nominal; Livox gives this only in a drawing.

LIDAR_PERIOD_NS = 100_000_000
LIDAR_MAX_AGE_NS = 300_000_000
CLIMB_RADIUS_M = .45
CLIMB_BELOW_M = .30  # The body and rotors hang below the sensor.
CLIMB_MARGIN_M = .35
BLIND_RING_M = .15
MIN_RETURN_FRACTION = .20


def scan_directions(count, frame):
    """Unit vectors in sensor FLU, even in solid angle, and different in each frame."""
    i = np.arange(count, dtype=np.float64) + frame * count
    # The plastic-number sequence fills the (azimuth, height) square without repeating.
    azimuth = 2. * math.pi * ((i * .7548776662466927) % 1.)
    low, high = (math.sin(math.radians(e)) for e in (ELEVATION_MIN_DEG, ELEVATION_MAX_DEG))
    z = low + (high - low) * ((i * .5698402909980532) % 1.)
    flat = np.sqrt(1. - z * z)
    return np.stack((flat * np.cos(azimuth), flat * np.sin(azimuth), z), axis=1)


def overhead_clear(points, rays, up_m):
    """Check a climb using returns in a gravity-level frame at the sensor: x, y, and z up.

    Straight up, inside 38 degrees of vertical, there is no measurement. A small object there
    is missed. A larger surface shows up as a ring just outside that cone, so the check
    widens with height to include the ring.
    """
    check = dict(sensor='mid360', rays=int(rays), returns=int(len(points)))
    if len(points) < MIN_RETURN_FRACTION * rays:
        return False, dict(check, reason='too few lidar returns')
    radius = np.hypot(points[:, 0], points[:, 1])
    height = points[:, 2]
    ring = height / math.tan(math.radians(ELEVATION_MAX_DEG)) + BLIND_RING_M
    inside = ((height > -CLIMB_BELOW_M) & (height < up_m + CLIMB_MARGIN_M)
              & (radius <= np.maximum(CLIMB_RADIUS_M, ring)))
    check['blocking_returns'] = int(np.count_nonzero(inside))
    if check['blocking_returns']:
        distance = np.linalg.norm(points, axis=1)
        nearest = np.flatnonzero(inside)[np.argmin(distance[inside])]
        return False, dict(check, reason='lidar return in climb path', nearest_m=float(distance[nearest]),
                           nearest_up_m=float(height[nearest]))
    return True, dict(check, reason='clear')


class Mid360:
    def __init__(self, stage, body_path, *, asset=None, cast=None, seed=360, rays=RAYS_PER_SCAN):
        self.body_path, self.rays, self.frame = body_path, rays, 0
        self.random = np.random.default_rng(seed)
        self.offset = np.asarray(BASE_IN_BODY_M) + (0., 0., ORIGIN_ABOVE_BASE_M)
        # Sensor axes are body FLU. The bridge works in body FRD.
        self.body_frd_from_sensor = np.diag([1., -1., -1., 1.])
        self.body_frd_from_sensor[:3, 3] = self.offset * (1., -1., -1.)
        if cast is None:
            from omni.physx import get_physx_scene_query_interface
            cast = get_physx_scene_query_interface().raycast_closest
        self.cast = cast
        if asset is not None:
            from pxr import Gf, UsdGeom
            mount = UsdGeom.Xform.Define(stage, body_path + '/Mid360Mount')
            mount.AddTranslateOp().Set(Gf.Vec3d(*BASE_IN_BODY_M))
            payload = UsdGeom.Xform.Define(stage, body_path + '/Mid360Mount/Mid360').GetPrim()
            payload.GetReferences().AddReference(str(asset))  # Display only: no mass, no collider.

    def scan(self, position, attitude_xyzw):
        """Cast from the simulated pose, and return only sensor-frame points."""
        from scipy.spatial.transform import Rotation

        rotation = Rotation.from_quat(attitude_xyzw)
        origin = np.asarray(position, dtype=float) + rotation.apply(self.offset)
        local = scan_directions(self.rays, self.frame)
        self.frame += 1
        distances = np.full(self.rays, np.nan)
        start = tuple(map(float, origin))
        aircraft = self.body_path.rsplit('/', 1)[0] + '/'
        for i, direction in enumerate(rotation.apply(local)):
            hit = self.cast(start, tuple(map(float, direction)), RANGE_MAX_M)
            # The aircraft's own shape would be masked out on the real sensor.
            if hit['hit'] and not str(hit.get('rigidBody', '')).startswith(aircraft):
                distances[i] = hit['distance']
        distances += self.random.normal(0., RANGE_SIGMA_M, self.rays)
        valid = np.isfinite(distances) & (distances >= RANGE_MIN_M)
        return local[valid] * distances[valid, None]
