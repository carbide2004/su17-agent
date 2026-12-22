"""Read registered Color RGB and axial Z depth from one Isaac render product."""
from __future__ import annotations

import numpy as np


class ColorCamera:
    def __init__(self, stage, body_path, cleanup):
        import omni.replicator.core as rep
        from pxr import UsdGeom

        body = stage.GetPrimAtPath(body_path)
        frames = body.GetPath().AppendPath("D435iMount/D435i/Frames")
        camera = UsdGeom.Camera.Get(stage, frames.AppendPath("Color/Camera"))
        optical = stage.GetPrimAtPath(frames.AppendPath("Color/Optical"))
        if not camera or not optical or camera.GetProjectionAttr().Get() != "perspective":
            raise RuntimeError("expected the D435i Color camera and optical frame")
        width, height = camera.GetPrim().GetAttribute("d435i:exampleResolution").Get()
        self.size = int(width), int(height)
        focal = camera.GetFocalLengthAttr().Get()
        ha, va = camera.GetHorizontalApertureAttr().Get(), camera.GetVerticalApertureAttr().Get()
        if (not all(np.isfinite((focal, ha, va))) or min(focal, ha, va) <= 0
                or not np.isclose(ha / va, width / height, rtol=1e-5)
                or camera.GetHorizontalApertureOffsetAttr().Get() != 0
                or camera.GetVerticalApertureOffsetAttr().Get() != 0):
            raise RuntimeError("expected a centered square-pixel D435i Color camera")
        self.intrinsics = dict(width=self.size[0], height=self.size[1],
                               fx=width*focal/ha, fy=height*focal/va,
                               cx=(width-1)/2, cy=(height-1)/2)

        cache = UsdGeom.XformCache()
        local_from_body = cache.GetLocalToWorldTransform(body)
        local_from_optical = cache.GetLocalToWorldTransform(optical)
        local_from_camera = cache.GetLocalToWorldTransform(camera.GetPrim())
        # These ratios of rigid transforms read the mount calibration only.
        # Neither dynamic USD transform is used as a world pose for geometry.
        body_flu_from_optical = np.asarray(local_from_optical * local_from_body.GetInverse()).T
        camera_from_optical = np.asarray(local_from_optical * local_from_camera.GetInverse()).T
        flu_to_frd = np.diag([1., -1., -1., 1.])
        self.body_frd_from_optical = flu_to_frd @ body_flu_from_optical
        if (not np.allclose(camera_from_optical, flu_to_frd, atol=1e-7)
                or not np.allclose(body_flu_from_optical[3], [0, 0, 0, 1], atol=1e-7)
                or not np.allclose(body_flu_from_optical[:3, :3].T @ body_flu_from_optical[:3, :3],
                                   np.eye(3), atol=1e-7)
                or not np.isclose(np.linalg.det(body_flu_from_optical[:3, :3]), 1, atol=1e-7)):
            raise RuntimeError("Color camera and optical axes do not agree")
        self.product = rep.create.render_product(str(camera.GetPath()), self.size)
        cleanup.callback(self.product.destroy)
        self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self.depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        for annotator in (self.rgb, self.depth):
            annotator.attach([self.product])
            cleanup.callback(annotator.detach, self.product.path)
        self.nurec = None
        if stage.GetPrimAtPath("/World/NuRecScene") and not stage.GetPrimAtPath("/World/DepthProxy/MatteDepthProxy"):
            from sitl_nurec_depth import NuRecDepth

            self.nurec = NuRecDepth(stage, self.product, self.intrinsics, cleanup)
        self.enable(False)

    def enable(self, enabled):
        self.product.hydra_texture.set_updates_enabled(enabled)

    def buffers(self):
        def pixels(ann):
            raw = ann.get_data()
            return np.asarray(raw.get("data") if isinstance(raw, dict) else raw)

        rgb, depth = pixels(self.rgb), pixels(self.depth)
        if depth.shape == (*self.size[::-1], 1):
            depth = depth[:, :, 0]
        if (rgb.ndim != 3 or rgb.shape[:2] != self.size[::-1] or rgb.shape[2] not in (3, 4)
                or rgb.dtype != np.uint8 or depth.shape != self.size[::-1] or depth.dtype.kind != "f"):
            raise RuntimeError(f"invalid Color RGB/depth buffers: {rgb.shape}, {depth.shape}")
        # Replicator may overwrite its buffers on the next stereo tick.
        rgb = np.array(rgb[:, :, :3], dtype=np.uint8, order="C", copy=True)
        depth = np.array(depth, dtype="<f4", order="C", copy=True)
        depth[~np.isfinite(depth) | (depth <= 0.)] = np.nan
        if self.nurec is not None:
            depth = self.nurec.combine(depth)
        if not np.any(np.isfinite(depth)):
            raise RuntimeError("Color depth has no valid pixels")
        return rgb, depth
