"""Run the existing warehouse VIO SITL with a private RGB-D and PX4 motion mailbox."""
from __future__ import annotations

import argparse
import inspect
import math
import os
from pathlib import Path
import sys
from time import monotonic_ns

from sitl_color import ColorCamera
from sitl_mailbox import SitlMailbox
from sitl_rangefinder import Rangefinder
from sitl_record import PoseLog
from sitl_scene import apply_scene_manifest


LANDING_RESERVE_S = 8
LANDING_GRACE_S = 30


def landing_trigger(step, hz, limit, wall_deadline, requested):
    if requested:
        return 'operator request'
    if wall_deadline is not None and monotonic_ns() >= wall_deadline:
        return 'wall clock limit'
    if step >= limit - LANDING_RESERVE_S * hz:
        return 'simulation time limit'
    return None


def add_hooks(legacy, bridge, motion_class):
    """Extend the known local tool in memory; leave its normal SITL path untouched."""
    source = inspect.getsource(legacy.run)

    def hook(anchor, replacement):
        nonlocal source
        if source.count(anchor) != 1:
            raise RuntimeError(f"vio_sitl_static.py changed at SITL hook: {anchor!r}")
        source = source.replace(anchor, replacement, 1)

    hook('args.instance, [-3, -5, .14], [0, 0, 0, 1], config=cfg)',
         'args.instance, [*args.spawn_xy, .14], [0, 0, 0, 1], config=cfg)')
    hook('    demo = None\n',
         '    if args.scene_manifest is not None:\n'
         '        apply_scene_manifest(stage, args.scene_manifest, args.scene, output_dir=root, presets=args.scene_preset)\n'
         '    color = ColorCamera(stage, BODY, cleanup)\n'
         '    ranges = {side: Rangefinder(BODY, side) for side in ("up", "down")}\n'
         '    demo = None\n')
    hook('    if args.translate:\n        from vio_sitl_motion import LocalPositionTest\n\n'
         '        motion_test = LocalPositionTest(cleanup, mavutil.mavlink, args.instance)\n',
         '    motion_test = YawHoldLink(cleanup, mavutil.mavlink, args.instance, bridge)\n')
    hook('    startup.write_text(sitl_vision_startup(source.read_text(encoding="utf-8"), hover=args.flight,\n'
         '                                          command_device=motion_test.device if motion_test else None),\n'
         '                       encoding="utf-8")\n',
         '    startup.write_text(motion_test.startup(sitl_vision_startup, source.read_text(encoding="utf-8")),\n'
         '                       encoding="utf-8")\n')
    hook('    truth_file = cleanup.enter_context((root/"sim-truth.csv").open("x", newline="", encoding="utf-8"))\n'
         '    truth = csv.writer(truth_file)\n'
         '    truth.writerow(["sim_link_us", "x_m", "y_m", "z_m", "armed"])\n', '')
    hook('    setpoints = None\n    if motion_test:\n'
         '        move_file = cleanup.enter_context((root/"move-setpoints.csv").open("x", newline="", encoding="utf-8"))\n'
         '        setpoints = csv.writer(move_file)\n'
         '        setpoints.writerow(["sim_link_us", "x_n_m", "y_e_m", "z_d_m", "phase"])\n',
         '    setpoints = csv.writer(cleanup.enter_context((root / "hold-setpoints.csv").open("x", newline="", encoding="utf-8")))\n'
         '    setpoints.writerow(["stamp_ns", "x_n_m", "y_e_m", "z_d_m", "yaw_deg", "phase"])\n'
         '    measured = csv.writer(cleanup.enter_context((root / "px4-motion.csv").open("x", newline="", encoding="utf-8")))\n'
         '    measured.writerow(["stamp_ns", "position_stamp_ns", "attitude_stamp_ns", "x_n_m", "y_e_m", "z_d_m",\n'
         '                       "v_n_mps", "v_e_mps", "v_d_mps", "yaw_deg", "yaw_rate_deg_s", "mode", "request_id"])\n'
         '    bridge.check_log = csv.writer(cleanup.enter_context((root / "clearance-checks.csv").open("x", newline="", encoding="utf-8")))\n'
         '    bridge.check_log.writerow(["measured_ns", "stamp_ns", "request_id", "mode", "sensor", "clear", "reason", "nearest_m",\n'
         '                               "x_n_m", "y_e_m", "z_d_m", "occupied", "unconfirmed", "visible",\n'
         '                               "unseen", "total"])\n'
         '    last_feedback_sample = None\n'
         '    ready_seen = False\n'
         '    landing_reason = landing_step = landing_check = None\n')
    hook('    for i in range(limit+2):\n',
         '    for i in range(limit + LANDING_GRACE_S*HZ + 2):\n')
    hook('        imu_sample = latest()\n',
         '        imu_sample = latest()\n'
         '        motion_test.drain(link._current_utime)\n')
    hook('            adapter.send(link._connection.mav, mavutil.mavlink, ts, (x, y, z), (qw, qx, qy, qz))\n',
         '            adapter.send(link._connection.mav, mavutil.mavlink, ts, (x, y, z), (qw, qx, qy, qz))\n'
         '            # Reuse the adapter conversion with the exact pose transmitted to PX4.\n'
         '            bridge.observe_estimate(ts, *adapter.agent_pose)\n')
    hook('        from vio_demo_camera import DemoCamera\n\n'
         '        demo = DemoCamera(stage, root / "video", cleanup)\n',
         '        demo = PoseLog(root, cleanup)\n')
    hook('            if demo is not None:\n'
         '                demo.save_frame(images[0], RES, i/HZ, link._current_utime, link.armed)\n',
         '            if demo is not None:\n'
         '                demo.save(t, i/HZ, vehicle.state, link.armed, bridge.mode)\n')
    hook('            images = capture(products)\n',
         '            need_capture = bridge.wants_exposure(t)\n'
         '            need_depth = bridge.wants_depth(t)\n'
         '            if need_capture or need_depth:\n'
         '                color.enable(True)\n'
         '            try:\n'
         '                images = capture(products)\n'
         '                if need_capture or need_depth:\n'
         '                    try:\n'
         '                        rgb, depth = color.buffers()\n'
         '                    except RuntimeError as exc:\n'
         '                        if need_depth:\n'
         '                            bridge.depth_unavailable(t)\n'
         '                        if need_capture:\n'
         '                            bridge.complete(error=str(exc))\n'
         '                    else:\n'
         '                        if need_depth:\n'
         '                            bridge.observe_depth(t, depth, color.intrinsics, color.body_frd_from_optical)\n'
         '                        if need_capture:\n'
         '                            bridge.expose(t, rgb, depth, color.intrinsics, color.body_frd_from_optical)\n'
         '            finally:\n'
         '                if need_capture or need_depth:\n'
         '                    color.enable(False)\n'
         '            if bridge.wants_range(t):\n'
         '                # Simulated truth places the ray. Only the measured distance leaves this call.\n'
         '                bridge.observe_range(t, ranges[bridge.motion.needs_range].measure(\n'
         '                    vehicle.state.position, vehicle.state.attitude))\n')
    hook('        if i % 5 == 0:\n            truth.writerow([link._current_utime, *xyz, int(link.armed)])\n'
         '        # Test truth is only logged and used to end the test if it leaves the\n'
         '        # test volume. It does not set the flight target or feed either estimator.\n',
         '        # Internal simulation guard only: never send truth to the mailbox or estimator.\n')
    hook('            if takeoff is None and i >= 6*HZ',
         '            if landing_reason is None:\n'
         '                landing_reason = landing_trigger(i, HZ, limit, args.wall_deadline_ns,\n'
         '                                                 i % (HZ//OFFBOARD_HZ) == 0 and\n'
         '                                                 (bridge.root.parent / "land.request").is_file())\n'
         '            if landing_reason is None and takeoff is None and i >= 6*HZ')
    # The old tool ended its short test 1.5 m from takeoff. The agent flies farther.
    hook('not np.all(np.isfinite(xyz)) or abs(displacement[2]) > 2.3 or np.linalg.norm(displacement[:2]) > 1.5:\n'
         '                abort_reason = "Iris left the simulated test volume"',
         'not np.all(np.isfinite(xyz)):\n'
         '                abort_reason = "simulated position is not finite"')
    start = source.index('            if motion_test:\n                motion_test.drain')
    end = source.index('        if i % HZ == 0:', start)
    hook(source[start:end], '''            if abort_reason or landing_reason:
                if landing_step is None:
                    landing_step = i
                    landing_reason = abort_reason or landing_reason
                    print(f"SITL_LANDING reason={landing_reason} sim_s={i/HZ:.3f} armed={link.armed}", flush=True)
                if not abort_reason and land is None and link.armed:
                    bridge.begin_landing_hold()
                    motion_test.update(t, link._current_utime)
                    if bridge.fault or not bridge.landing_pending:
                        abort_reason = bridge.fault or "no authorized hold before landing"
                        bridge.stop(abort_reason)
                        break
                    if not bridge.confirmed or bridge.mode != "airborne_hold":
                        if i - landing_step >= 5*HZ:
                            abort_reason = "landing hold timed out"
                            bridge.stop(abort_reason)
                            break
                        if i % (HZ//OFFBOARD_HZ) == 0:
                            position, yaw = bridge.setpoint()
                            motion_test.send_setpoint(link._current_utime, position, yaw)
                            setpoints.writerow([t, *(position if position is not None else ("", "", "")), yaw, bridge.mode])
                        continue
                    landing_check = ranges["down"].landing_check(
                        vehicle.state.position, vehicle.state.attitude, -bridge.feedback.position[2])
                    print(f"SITL_LANDING_CHECK sim_s={i/HZ:.3f} {landing_check}", flush=True)
                    if not landing_check["clear"]:
                        # Terminate the simulated trial as failed. Never command a blind
                        # descent or silently substitute an unapproved lateral maneuver.
                        abort_reason = "landing denied: " + landing_check["reason"]
                        bridge.stop(abort_reason)
                        break
                bridge.stop(abort_reason)
                if land is None and link.armed:
                    land = executor.submit(commander, "land")
                if not link.armed:
                    if land is not None and land.done() and land.result() == 0:
                        print(f"SITL_DISARMED sim_s={i/HZ:.3f}", flush=True)
                        break
                    if takeoff is None:
                        break
                if i - landing_step >= LANDING_GRACE_S*HZ:
                    abort_reason = abort_reason or "PX4 did not confirm landing and disarm"
                    break
            elif link.armed and i >= 17*HZ:
                motion_test.update(t, link._current_utime)
                feedback = bridge.feedback
                if feedback is not None:
                    sample = feedback.position_stamp, feedback.attitude_stamp
                    if sample != last_feedback_sample:
                        last_feedback_sample = sample
                        measured.writerow([t, *sample, *feedback.position, *feedback.velocity, feedback.yaw_deg,
                                           feedback.yaw_rate_deg_s, bridge.mode, bridge.result['request_id']])
                if motion_test.prestream_ns is not None and t-motion_test.prestream_ns >= 1_500_000_000:
                    if offboard_request is None:
                        offboard_request = executor.submit(commander, "mode", "offboard")
                if offboard_request is not None and offboard_request.done() and offboard_request.result() != 0:
                    bridge.stop("PX4 rejected Offboard request")
                if i >= 30*HZ and not ready_seen:
                    bridge.stop("PX4 did not establish airborne hold")
                if bridge.fault:
                    abort_reason = bridge.fault
                    if land is None and link.armed:
                        land = executor.submit(commander, "land")
                elif motion_test.origin is not None and i % (HZ//OFFBOARD_HZ) == 0:
                    position, yaw = bridge.setpoint()
                    motion_test.send_setpoint(link._current_utime, position, yaw)
                    setpoints.writerow([t, *(position if position is not None else ('', '', '')), yaw, bridge.mode])
                ready_seen |= bridge.ready
            elif ready_seen:
                abort_reason = "PX4 disarmed before the end of the run"
                bridge.stop(abort_reason)
            else:
                bridge.stamp = t
                bridge.publish()
''')
    hook('    mode = "translate" if args.translate else "hover" if args.hover else "disarmed"\n',
         '    mode = "agent"\n'
         '    if not ready_seen and abort_reason is None:\n'
         '        abort_reason = "PX4 did not establish airborne hold"\n')
    hook('report = {"scene": "Warehouse with Forklifts",',
         'report = {"scene": "Warehouse with Forklifts" if args.scene.name == "warehouse_with_forklifts.usd" else args.scene.stem, '
         '"scene_usd": str(args.scene), "spawn_xy_m": args.spawn_xy,')
    hook('              "land_exit": land.result() if land and land.done() else None,\n',
         '              "land_exit": land.result() if land and land.done() else None,\n'
         '              "landing_reason": landing_reason, "landing_check": landing_check, "disarmed_at_end": not link.armed,\n')
    hook('sent < CAM_HZ * args.seconds * .8', 'sent < CAM_HZ * (i/HZ) * .8')
    hook(' armed={link.armed} z={xyz[2]:.3f}', ' armed={link.armed} mailbox={bridge.mode}')

    class VisionAdapter(legacy.SitlVisionOdometry):
        def body_pose(self, *args):
            self.agent_pose = super().body_pose(*args)
            return self.agent_pose

    namespace = dict(vars(legacy), bridge=bridge, YawHoldLink=motion_class,
                     ColorCamera=ColorCamera, Rangefinder=Rangefinder, PoseLog=PoseLog,
                     apply_scene_manifest=apply_scene_manifest,
                     SitlVisionOdometry=VisionAdapter,
                     landing_trigger=landing_trigger, LANDING_GRACE_S=LANDING_GRACE_S)
    exec(compile(source, legacy.__file__ + " [SU17 Agent hooks]", "exec"), namespace)
    return namespace["run"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--tools-dir", type=Path, default=root / "tools")
    parser.add_argument("--run-dir", type=Path, required=True, help="New private mailbox directory")
    parser.add_argument("--seconds", type=int, default=120, help="Nominal simulation budget, including takeoff and landing (45–900 s)")
    parser.add_argument("--wall-seconds", type=int, metavar="SECONDS", help="Wall time from launch before requesting landing")
    parser.add_argument("--output", type=Path, required=True, help="New logs directory, separate from the mailbox")
    for name in ("scene", "asset", "experience", "px4", "basalt-stream", "basalt-template", "basalt-config"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--instance", type=int, required=True)
    parser.add_argument("--spawn-xy", type=float, nargs=2, default=(-3., -5.), metavar=("X", "Y"),
                        help="Iris launch centre in the USD stage, in metres")
    parser.add_argument("--enable-move-body", action="store_true", help="Enable forward and vertical movement in SITL only")
    parser.add_argument("--record-demo", action="store_true", help="Log simulated poses to OUTPUT/poses.csv for rendering after the flight")
    parser.add_argument("--scene-manifest", type=Path, help="Optional JSON manifest to enrich the warehouse scene and export ground truth")
    parser.add_argument("--scene-preset", action="append", default=[], help="Optional obstacle/scenario preset name from the scene manifest")
    args, kit = parser.parse_known_args()
    if not all(map(math.isfinite, args.spawn_xy)):
        parser.error("--spawn-xy requires finite coordinates")
    if not (45 <= args.seconds <= 900 and 10 <= args.instance <= 50 and 0 <= args.gpu < 8):
        parser.error("require --seconds 45–900, --instance 10–50 and --gpu 0–7")
    if args.wall_seconds is not None and args.wall_seconds <= 0:
        parser.error("--wall-seconds must be positive")
    args.wall_deadline_ns = (monotonic_ns() + args.wall_seconds * 1_000_000_000
                             if args.wall_seconds is not None else None)
    mailbox = args.run_dir.absolute()
    output = args.output.resolve()
    if mailbox.resolve() != mailbox:
        parser.error("--run-dir must not contain symbolic links or parent-directory segments")
    if output == mailbox or mailbox in output.parents or output in mailbox.parents:
        parser.error("--run-dir and --output must be separate directory trees")
    if os.name != "posix" or os.environ.get("MAVLINK20") != "1":
        parser.error("this bridge needs the Linux Isaac/PX4 environment with MAVLINK20=1")

    tools = args.tools_dir.resolve(strict=True)
    sys.path.insert(1, str(tools))
    import vio_sitl_static as legacy
    from sitl_yaw_link import make_link
    from vio_sitl_motion import LocalPositionTest

    args.output = output
    args.flight = args.hover = True
    args.translate = False
    for name in ("scene", "asset", "experience", "px4", "basalt_stream", "basalt_template", "basalt_config"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    if args.scene_manifest is not None:
        args.scene_manifest = args.scene_manifest.resolve(strict=True)
    sys.argv = [sys.argv[0], *kit]
    os.umask(0o077)
    bridge = SitlMailbox(mailbox, move_enabled=args.enable_move_body)
    try:
        legacy.run = add_hooks(legacy, bridge, make_link(LocalPositionTest))
        legacy.parse = lambda: args
        legacy.main()
    except BaseException as exc:
        bridge.stop(f"SITL exited: {type(exc).__name__}")
        raise
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
