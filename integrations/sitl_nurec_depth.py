"""Axial depth for SU17 NuRec scenes, without putting a matte surface in the RGB path."""
import numpy as np
import warp as wp
from pxr import UsdGeom


@wp.kernel
def _cast(mesh: wp.uint64, origin: wp.vec3, right: wp.vec3, up: wp.vec3, forward: wp.vec3,
          intrinsics: wp.vec4, near: float, far: float, depth: wp.array2d(dtype=float)):
    row, col = wp.tid()
    x = (float(col) - intrinsics[2]) / intrinsics[0]
    y = (float(row) - intrinsics[3]) / intrinsics[1]
    ray = forward + right * x - up * y
    length = wp.length(ray)
    hit = wp.mesh_query_ray(mesh, origin + near * ray, ray / length, (far - near) * length)
    depth[row, col] = wp.inf
    if hit.result:
        # distance_to_image_plane is optical Z, not distance along a unit ray.
        depth[row, col] = near + hit.t / length


class NuRecDepth:
    def __init__(self, stage, product, intrinsics, cleanup):
        import omni.replicator.core as rep

        vertices, indices = [], []
        cache = UsdGeom.XformCache()
        for name in ("LidarCollisionMesh", "FloorCollider"):
            mesh = UsdGeom.Mesh.Get(stage, "/World/Collision/" + name)
            if not mesh and name == "FloorCollider":
                continue
            if not mesh or not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
                raise RuntimeError(f"expected a static triangle mesh for NuRec depth: {name}")
            transform = np.asarray(cache.GetLocalToWorldTransform(mesh.GetPrim()))
            points = np.asarray(mesh.GetPointsAttr().Get())
            indices.append(np.asarray(mesh.GetFaceVertexIndicesAttr().Get()) + sum(map(len, vertices)))
            vertices.append(points @ transform[:3, :3] + transform[3, :3])

        device = wp.get_device("cuda:0")  # SITL exposes one CUDA device by UUID.
        self.mesh = wp.Mesh(points=wp.array(np.vstack(vertices), dtype=wp.vec3, device=device),
                            indices=wp.array(np.concatenate(indices), dtype=wp.int32, device=device))
        self.k = wp.vec4(*(float(intrinsics[key]) for key in ("fx", "fy", "cx", "cy")))
        self.z = wp.empty((intrinsics["height"], intrinsics["width"]), dtype=float, device=device)
        self.params = rep.AnnotatorRegistry.get_annotator("CameraParams")
        self.params.attach([product])
        cleanup.callback(self.params.detach, product.path)

    def combine(self, native):
        # Use this render product's exposure, even when USD physics updates are asynchronous.
        data = self.params.get_data()
        if not isinstance(data, dict) or "cameraViewTransform" not in data or "cameraNearFar" not in data:
            raise RuntimeError("NuRec depth missing render camera parameters")
        view = np.asarray(data["cameraViewTransform"], dtype=float)
        if view.size != 16 or not np.isfinite(view).all():
            raise RuntimeError("invalid NuRec render camera transform")
        try:
            world = np.linalg.inv(view.reshape(4, 4))
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("singular NuRec render camera transform") from exc
        near, far = map(float, data["cameraNearFar"])
        right, up, back, origin = (wp.vec3(*v) for v in world[:, :3])
        wp.launch(_cast, dim=self.z.shape, device=self.z.device,
                  inputs=[self.mesh.id, origin, right, up, -back, self.k, near, far, self.z])
        # Visible RTX actors still occlude the static scan.
        native[(native < near) | (native >= far)] = np.nan
        np.fmin(native, self.z.numpy(), out=native)
        native[~np.isfinite(native)] = np.nan
        return native
