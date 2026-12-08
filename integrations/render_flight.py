"""Render chase and onboard views of a finished flight from its logged simulated poses.

The flight is not simulated again: each logged pose places the aircraft in the same scene, and one frame is rendered.
Rotor spin is drawn for looks. Nothing here feeds the Agent.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys
import traceback

BODY = '/World/Iris/body'
SIZE = 1280, 720
BEHIND_M, RIGHT_M, ABOVE_M = 2.4, .7, .8
START_M, WALL_M = .6, .3  # skip the aircraft itself; stay off surfaces
FOLLOW = .06  # share of the remaining heading error taken per 30 Hz pose
SPIN_DEG = 67.


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'asset', 'experience', 'poses', 'output'):
        p.add_argument(f'--{name}', type=Path, required=True)
    p.add_argument('--tools-dir', type=Path, required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--start', type=float, default=0., help='first simulation second')
    p.add_argument('--stop', type=float, default=1e9)
    p.add_argument('--limit', type=int, help='render at most this many frames')
    p.add_argument('--stride', type=int, default=1, help='render every Nth pose row (e.g., 2 for faster 15 Hz footage)')
    p.add_argument('--scene-manifest', type=Path, help='Optional JSON scene manifest matching the flight')
    p.add_argument('--scene-preset', action='append', default=[], help='Optional preset name from the scene manifest')
    args, kit = p.parse_known_args()
    sys.argv = [sys.argv[0], *kit]
    return args


def run(args):
    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image
    from contextlib import ExitStack
    from omni.physx import get_physx_scene_query_interface
    from pegasus.simulator.params import ROBOTS
    from pxr import Gf, UsdGeom
    from scipy.spatial.transform import Rotation
    from sitl_color import ColorCamera
    from sitl_scene import apply_scene_manifest
    from vio_d435i_mount import mount_d435i

    stage = omni.usd.get_context().get_stage()
    if args.scene_manifest is not None:
        apply_scene_manifest(stage, args.scene_manifest, args.scene, output_dir=None, presets=args.scene_preset)
    root = stage.DefinePrim('/World/Iris', 'Xform')
    root.GetReferences().AddReference(ROBOTS['Iris'])
    body = stage.GetPrimAtPath(BODY)
    if not body:
        raise RuntimeError('Iris body not found')
    mount_d435i(stage, body, args.asset)
    cache = UsdGeom.XformCache()
    body_in_root = cache.GetLocalToWorldTransform(body) * cache.GetLocalToWorldTransform(root).GetInverse()
    xform = UsdGeom.Xformable(root)
    xform.ClearXformOpOrder()
    place = xform.AddTransformOp(opSuffix='replay')
    rotors = []
    for prim in root.GetChildren():
        if prim.GetName().startswith('rotor') and prim.IsA(UsdGeom.Xformable):
            rotors.append((UsdGeom.Xformable(prim), UsdGeom.Xformable(prim).GetLocalTransformation()))
    camera_path = '/World/Su17DemoCamera'
    camera = UsdGeom.Camera.Define(stage, camera_path)
    view = UsdGeom.Xformable(camera).AddTransformOp()
    camera.CreateFocalLengthAttr().Set(20.)
    camera.CreateHorizontalApertureAttr().Set(22.)
    camera.CreateVerticalApertureAttr().Set(22. * SIZE[1] / SIZE[0])
    camera.CreateClippingRangeAttr().Set(Gf.Vec2f(.05, 100.))
    product = rep.create.render_product(camera_path, SIZE)
    annotator = rep.AnnotatorRegistry.get_annotator('rgb')
    annotator.attach([product])
    rep.orchestrator.set_capture_on_play(False)

    for name in ('chase', 'onboard'):
        (args.output / name).mkdir(parents=True)
    with ExitStack() as cleanup:
        color = ColorCamera(stage, BODY, cleanup)
        color.enable(True)
        # Scene queries need one parsed physics scene. The timeline is never played.
        import omni.physx
        omni.physx.get_physx_interface().force_load_physics_from_usd()
        # Loading physics rewrites the transforms of rigid bodies, so replace them afterwards.
        rotor_ops = []
        for item, local in rotors:
            item.ClearXformOpOrder()
            rotor_ops.append((item.AddTransformOp(opSuffix='replay'), local))
        cast = get_physx_scene_query_interface().raycast_closest
        rows = list(csv.DictReader(args.poses.open(encoding='utf-8')))
        stride = max(1, int(args.stride))
        rows = [r for r in rows if args.start <= float(r['sim_s']) <= args.stop][::stride][:args.limit]
        index = csv.writer(cleanup.enter_context((args.output / 'frames.csv').open('x', newline='', buffering=1)))
        index.writerow(['frame', 'sim_s', 'stamp_ns', 'wall_monotonic_ns', 'armed', 'mode', 'x_m', 'y_m', 'z_m', 'yaw_deg'])
        yaw_shown, spin = None, 0.
        print(f'RENDER_START {len(rows)} frames', flush=True)

        def step():
            rep.orchestrator.step(rt_subframes=1, pause_timeline=False, delta_time=0.)

        for number, row in enumerate(rows):
            position = np.array([float(row[k]) for k in ('x_m', 'y_m', 'z_m')])
            quat = [float(row[k]) for k in ('qx', 'qy', 'qz', 'qw')]
            rotation = Rotation.from_quat(quat)
            pose = Gf.Matrix4d().SetRotate(Gf.Quatd(quat[3], Gf.Vec3d(*quat[:3])))
            pose.SetTranslateOnly(Gf.Vec3d(*map(float, position)))
            place.Set(body_in_root.GetInverse() * pose)
            if row['armed'] == '1':
                spin += SPIN_DEG
            for k, (op, local) in enumerate(rotor_ops):
                turn = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), spin if k % 2 else -spin))
                op.Set(turn * local)
            x, y, _ = rotation.apply([1., 0., 0.])
            yaw = float(np.arctan2(y, x))
            if yaw_shown is None:
                yaw_shown = yaw
            yaw_shown += FOLLOW * float(np.arctan2(np.sin(yaw - yaw_shown), np.cos(yaw - yaw_shown)))
            ahead = np.array([np.cos(yaw_shown), np.sin(yaw_shown), 0.])
            right = np.array([ahead[1], -ahead[0], 0.])
            offset = -BEHIND_M * ahead + RIGHT_M * right + [0., 0., ABOVE_M]
            length = float(np.linalg.norm(offset))
            offset /= length
            hit = cast(tuple(map(float, position + offset * START_M)), tuple(map(float, offset)), length - START_M + WALL_M)
            if hit['hit'] and not str(hit.get('collision', '')).startswith('/World/Iris/'):
                length = max(START_M, START_M + hit['distance'] - WALL_M)
            eye = position + offset * length
            look = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, position + ahead * 1.5)),
                                           Gf.Vec3d(0., 0., 1.))
            view.Set(look.GetInverse())
            if number == 0:
                for _ in range(12):
                    step()
            step()
            raw = annotator.get_data()
            image = np.asarray(raw.get('data') if isinstance(raw, dict) else raw)
            rgb, _ = color.buffers()
            name = f'{number:06d}.jpg'
            Image.fromarray(np.ascontiguousarray(image[:, :, :3])).save(args.output / 'chase' / name, quality=92)
            Image.fromarray(rgb).save(args.output / 'onboard' / name, quality=90)
            index.writerow([number, row['sim_s'], row['stamp_ns'], row['wall_monotonic_ns'], row['armed'], row['mode'],
                            *np.round(position, 3), f'{np.degrees(yaw):.1f}'])
            if number % 300 == 0:
                print(f'RENDER_PROGRESS {number}/{len(rows)}', flush=True)
        print('RENDER_DONE', flush=True)


def main():
    args = parse()
    os.umask(0o077)
    for name in ('scene', 'asset', 'experience', 'poses', 'tools_dir'):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    if args.scene_manifest is not None:
        args.scene_manifest = args.scene_manifest.resolve(strict=True)
    args.output.mkdir(exist_ok=False)
    args.output = args.output.resolve()
    sys.path.insert(1, str(args.tools_dir))
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'active_gpu': args.gpu, 'physics_gpu': 0, 'multi_gpu': False,
                         'limit_cpu_threads': 8, 'open_usd': str(args.scene), 'create_new_stage': False,
                         'disable_viewport_updates': True,
                         'extra_args': ['--/renderer/multiGpu/autoEnable=false', '--/app/asyncRendering=false']},
                        experience=str(args.experience))
    try:
        run(args)
    except BaseException:
        traceback.print_exc()  # Kit can exit without showing it.
        sys.stderr.flush()
        raise
    finally:
        app.close(wait_for_replicator=False)


if __name__ == '__main__':
    main()
