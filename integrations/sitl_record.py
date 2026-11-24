"""Optional demo footage: a chase view and the onboard color view. Nothing here reaches the Agent or PX4."""
from __future__ import annotations

import csv
from time import monotonic_ns

import numpy as np

SIZE = 1280, 720
EVERY = 2  # camera ticks per saved frame, so 15 Hz
BEHIND_M, RIGHT_M, ABOVE_M = 2.4, .7, .8
START_M, WALL_M = .6, .3  # skip the aircraft itself; stay off colliders
FOLLOW = .12  # share of the remaining heading error taken per frame


class ChaseCamera:
    """Follows the simulated pose. Stops short of colliders between it and the aircraft."""

    def __init__(self, stage, directory, cleanup, body_path='/World/Iris/body'):
        import omni.replicator.core as rep
        from omni.physx import get_physx_scene_query_interface
        from pxr import Gf, UsdGeom

        self.aircraft = body_path.rsplit('/', 1)[0] + '/'
        self.cast = get_physx_scene_query_interface().raycast_closest
        path = '/World/Su17DemoCamera'
        camera = UsdGeom.Camera.Define(stage, path)
        self.transform = UsdGeom.Xformable(camera).AddTransformOp()
        camera.CreateFocalLengthAttr().Set(20.)
        camera.CreateHorizontalApertureAttr().Set(22.)
        camera.CreateVerticalApertureAttr().Set(22. * SIZE[1] / SIZE[0])
        camera.CreateClippingRangeAttr().Set(Gf.Vec2f(.05, 100.))
        self.product = rep.create.render_product(path, SIZE)
        cleanup.callback(self.product.destroy)
        self.rgb = rep.AnnotatorRegistry.get_annotator('rgb')
        self.rgb.attach([self.product])
        cleanup.callback(self.rgb.detach, [self.product])
        for name in ('chase', 'onboard'):
            (directory / name).mkdir(parents=True)
        self.directory = directory
        self.index = csv.writer(cleanup.enter_context(
            (directory / 'frames.csv').open('x', newline='', encoding='utf-8', buffering=1)))
        self.index.writerow(['frame', 'sim_s', 'wall_monotonic_ns', 'armed', 'mode', 'height_m'])
        self.ticks = self.frame = 0
        self.yaw = None
        self.height = 0.
        self.enable(False)

    def enable(self, enabled):
        self.product.hydra_texture.set_updates_enabled(enabled)

    def due(self):
        self.ticks += 1
        return self.ticks % EVERY == 1

    def aim(self, position, attitude_xyzw):
        from pxr import Gf
        from scipy.spatial.transform import Rotation

        x, y, _ = Rotation.from_quat(attitude_xyzw).apply([1., 0., 0.])
        yaw = float(np.arctan2(y, x))
        if self.yaw is None:
            self.yaw = yaw
        self.yaw += FOLLOW * float(np.arctan2(np.sin(yaw - self.yaw), np.cos(yaw - self.yaw)))
        ahead = np.array([np.cos(self.yaw), np.sin(self.yaw), 0.])
        right = np.array([ahead[1], -ahead[0], 0.])
        position = np.asarray(position, dtype=float)
        self.height = float(position[2])
        offset = -BEHIND_M * ahead + RIGHT_M * right + [0., 0., ABOVE_M]
        length = float(np.linalg.norm(offset))
        offset /= length
        hit = self.cast(tuple(map(float, position + offset * START_M)), tuple(map(float, offset)),
                        length - START_M + WALL_M)
        if hit['hit'] and not str(hit.get('rigidBody', '')).startswith(self.aircraft):
            length = max(START_M, START_M + hit['distance'] - WALL_M)
        eye = position + offset * length
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, position + ahead * 1.5)),
                                       Gf.Vec3d(0., 0., 1.))
        self.transform.Set(view.GetInverse())
        self.enable(True)

    def save(self, sim_s, armed, mode, onboard):
        from PIL import Image

        raw = self.rgb.get_data()
        image = np.asarray(raw.get('data') if isinstance(raw, dict) else raw)
        if image.ndim != 3 or image.shape[:2] != SIZE[::-1] or image.shape[2] < 3 or image.dtype != np.uint8:
            return  # Missing footage is no reason to stop a flight.
        name = f'{self.frame:06d}.jpg'
        Image.fromarray(np.ascontiguousarray(image[:, :, :3])).save(self.directory / 'chase' / name, quality=90)
        if onboard is not None:
            Image.fromarray(onboard).save(self.directory / 'onboard' / name, quality=88)
        self.index.writerow([self.frame, f'{sim_s:.3f}', monotonic_ns(), int(armed), mode, f'{self.height:.3f}'])
        self.frame += 1
