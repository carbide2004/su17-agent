"""Render a 360-degree hover preview video and 4-direction snapshots from the spawn point."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

SIZE = (1280, 720)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "experience", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--scene-manifest", type=Path, required=True)
    p.add_argument("--scene-preset", action="append", default=[])
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--frames", type=int, default=480, help="Total frames for a full 360-deg pan (20s @ 24fps)")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--eye-z", type=float, default=1.86, help="Hover eye altitude in meters")
    p.add_argument("--pitch-deg", type=float, default=-4.0, help="Slight downward tilt in degrees")
    p.add_argument("--closeups", action="store_true", help="Also render 4 close-up shots of scene anomalies")
    args, kit = p.parse_known_args()
    sys.argv = [sys.argv[0], *kit]
    return args


def _compass_label(ned_deg: float) -> str:
    d = ned_deg % 360.0
    dirs = [
        (0, "N"), (45, "NE"), (90, "E"), (135, "SE"),
        (180, "S"), (225, "SW"), (270, "W"), (315, "NW"), (360, "N"),
    ]
    best = min(dirs, key=lambda x: abs(x[0] - d))[1]
    return f"{best} ({d:05.1f} deg NED)"


def run(args):
    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image, ImageDraw
    from pxr import Gf, UsdGeom
    from sitl_scene import apply_scene_manifest

    stage = omni.usd.get_context().get_stage()
    truth = apply_scene_manifest(
        stage, args.scene_manifest, args.scene, output_dir=args.output, presets=args.scene_preset
    )
    print(f"SCENE_POPULATED summary={truth['summary']}", flush=True)

    spawn = truth["spawn_enu_m"]
    eye = Gf.Vec3d(float(spawn[0]), float(spawn[1]), float(args.eye_z))

    # Match D435i RGB camera optics (~69 deg horizontal FOV, fx=931.2 at 1280px).
    camera_path = "/World/Su17PreviewCamera"
    camera = UsdGeom.Camera.Define(stage, camera_path)
    view = UsdGeom.Xformable(camera).AddTransformOp()
    camera.CreateFocalLengthAttr().Set(16.0)
    camera.CreateHorizontalApertureAttr().Set(22.0)
    camera.CreateVerticalApertureAttr().Set(22.0 * SIZE[1] / SIZE[0])
    camera.CreateClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))

    product = rep.create.render_product(camera_path, SIZE)
    annotator = rep.AnnotatorRegistry.get_annotator("rgb")
    annotator.attach([product])
    rep.orchestrator.set_capture_on_play(False)

    frames_dir = args.output / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    pitch_rad = math.radians(args.pitch_deg)

    def set_look(enu_yaw_rad: float):
        dx = math.cos(enu_yaw_rad) * math.cos(pitch_rad)
        dy = math.sin(enu_yaw_rad) * math.cos(pitch_rad)
        dz = math.sin(pitch_rad)
        target = eye + Gf.Vec3d(dx * 5.0, dy * 5.0, dz * 5.0)
        look = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0.0, 0.0, 1.0))
        view.Set(look.GetInverse())

    def step():
        rep.orchestrator.step(rt_subframes=1, pause_timeline=False, delta_time=0.0)

    # Start facing East (+X, ENU yaw=0, NED=90), pan CCW: E -> N -> W -> S -> E.
    set_look(0.0)
    for _ in range(16):
        step()

    cardinal_targets = {
        "view_01_east.jpg": 0,
        "view_02_north.jpg": args.frames // 4,
        "view_03_west.jpg": args.frames // 2,
        "view_04_south.jpg": (3 * args.frames) // 4,
    }
    cardinal_imgs = {}

    for idx in range(args.frames):
        enu_yaw = 2.0 * math.pi * (idx / args.frames)
        ned_deg = (90.0 - math.degrees(enu_yaw)) % 360.0
        set_look(enu_yaw)
        step()
        raw = annotator.get_data()
        arr = np.asarray(raw.get("data") if isinstance(raw, dict) else raw)
        img = Image.fromarray(np.ascontiguousarray(arr[:, :, :3]))
        draw = ImageDraw.Draw(img)
        hud = f"SU17 Warehouse Rich | Spawn Hover z={args.eye_z:.2f}m | Heading: {_compass_label(ned_deg)}"
        draw.rectangle([14, 14, 14 + len(hud) * 7 + 16, 42], fill=(16, 20, 24))
        draw.text((22, 22), hud, fill=(245, 248, 250))
        img.save(frames_dir / f"{idx:04d}.jpg", quality=92)
        for cname, cidx in cardinal_targets.items():
            if idx == cidx:
                img.save(args.output / cname, quality=94)
                cardinal_imgs[cname] = img.copy()
        if idx % 40 == 0:
            print(f"PREVIEW_PROGRESS {idx}/{args.frames}", flush=True)

    # Save 2x2 overview contact sheet.
    ordered = [cardinal_imgs[k] for k in sorted(cardinal_imgs)]
    if len(ordered) == 4:
        w, h = SIZE[0] // 2, SIZE[1] // 2
        sheet = Image.new("RGB", (w * 2, h * 2))
        for pos, im in zip(((0, 0), (w, 0), (0, h), (w, h)), ordered):
            sheet.paste(im.resize((w, h), Image.Resampling.LANCZOS), pos)
        sheet.save(args.output / "overview_4views.jpg", quality=93)

    if args.closeups:
        # 4 close-up inspection views of the realistic anomalies & signage
        shots = [
            ("closeup_01_leak.jpg", (-3.2, -5.8, 1.95), (-4.5, -9.8, 1.15), "Anomaly 1 & 5: S-01 Leak + CHEM-07 / S-02 Misplaced Drum"),
            ("closeup_02_overhang.jpg", (-5.8, 1.6, 2.85), (-8.6, 1.6, 2.85), "Anomaly 2: W-02 Carton Bay Overhang + SKU-4082"),
            ("closeup_03_fallen.jpg", (-2.6, -3.6, 1.45), (-0.7, -2.4, 0.35), "Anomaly 3: Fallen Aisle Cargo + URGENT-99"),
            ("closeup_04_electrical.jpg", (5.5, -8.0, 1.55), (5.5, -11.9, 1.30), "Anomaly 4: Wall-Flush 400V Panel Blocked + Fire Station"),
        ]
        cimgs = []
        for fname, cam_xyz, tgt_xyz, title in shots:
            look = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*cam_xyz), Gf.Vec3d(*tgt_xyz), Gf.Vec3d(0.0, 0.0, 1.0))
            view.Set(look.GetInverse())
            for _ in range(4):
                step()
            raw = annotator.get_data()
            arr = np.asarray(raw.get("data") if isinstance(raw, dict) else raw)
            im = Image.fromarray(np.ascontiguousarray(arr[:, :, :3]))
            draw = ImageDraw.Draw(im)
            draw.rectangle([14, 14, 14 + len(title) * 7 + 20, 42], fill=(16, 20, 24))
            draw.text((22, 22), title, fill=(245, 248, 250))
            im.save(args.output / fname, quality=94)
            cimgs.append(im)
        w, h = SIZE[0] // 2, SIZE[1] // 2
        asheet = Image.new("RGB", (w * 2, h * 2))
        for pos, im in zip(((0, 0), (w, 0), (0, h), (w, h)), cimgs):
            asheet.paste(im.resize((w, h), Image.Resampling.LANCZOS), pos)
        asheet.save(args.output / "anomalies_4views.jpg", quality=93)

    # Encode MP4 with ffmpeg if available, else OpenCV fallback.
    mp4_path = args.output / "warehouse_rich_360.mp4"
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        subprocess.run(
            [
                ffmpeg, "-y", "-framerate", str(args.fps),
                "-i", str(frames_dir / "%04d.jpg"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                str(mp4_path),
            ],
            check=True,
        )
    else:
        import cv2
        writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, SIZE)
        for idx in range(args.frames):
            bgr = cv2.imread(str(frames_dir / f"{idx:04d}.jpg"))
            writer.write(bgr)
        writer.release()
    print(f"PREVIEW_DONE mp4={mp4_path}", flush=True)


def main():
    args = parse()
    os.umask(0o077)
    for name in ("scene", "experience", "scene_manifest"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    args.output.mkdir(parents=True, exist_ok=True)
    args.output = args.output.resolve()
    from isaacsim import SimulationApp
    app = SimulationApp(
        {
            "headless": True,
            "active_gpu": args.gpu,
            "physics_gpu": 0,
            "multi_gpu": False,
            "limit_cpu_threads": 8,
            "open_usd": str(args.scene),
            "create_new_stage": False,
            "disable_viewport_updates": True,
            "extra_args": ["--/renderer/multiGpu/autoEnable=false", "--/app/asyncRendering=false"],
        },
        experience=str(args.experience),
    )
    try:
        run(args)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
