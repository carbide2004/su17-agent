"""Private file protocol and yaw-only control for the local Isaac/PX4 run."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile
from time import monotonic_ns
from uuid import uuid4

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


SECOND = 1_000_000_000
FEEDBACK_NS = 220_000_000
VIO_NS = 250_000_000
STATUS_NS = 40_000_000
SETTLE_NS = 350_000_000
YAW_LIMIT_DEG = 47.0  # 45 degree tool limit, plus a small telemetry sampling margin.
POSITION_TOL_M = 0.20
SPEED_TOL_MPS = 0.18
YAW_TOL_DEG = 3.0
YAW_RATE_TOL_DEG_S = 5.0


def angle(degrees):
    return (degrees + 180.) % 360. - 180.


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".status-", delete=False) as temporary:
        tmp = Path(temporary.name)
        try:
            json.dump(value, temporary, separators=(",", ":"), allow_nan=False)
            temporary.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def read_request(path):
    # Never block a control tick on a FIFO or read elsewhere through a symlink.
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return None
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or (hasattr(os, "getuid") and info.st_uid != os.getuid())
                or not 0 < info.st_size <= 4096):
            return None
        try:
            data = json.loads(stream.read(4096))
        except (ValueError, RecursionError):
            return None
    if not isinstance(data, dict):
        return None
    ident = data.get("id")
    if not isinstance(ident, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,96}", ident):
        return None
    if re.fullmatch(r"[ca][0-9]+", ident):
        return None
    return data


def write_frame(root, ident, rgb, depth):
    pending = root / f".frame-{uuid4().hex}"
    pending.mkdir()  # The parent is already private; CLI uses umask 077.
    try:
        with (pending / "rgb.jpg").open("xb") as file:
            Image.fromarray(rgb).save(file, format="JPEG", quality=88, subsampling=0)
        with (pending / "depth.f32le").open("xb") as file:
            file.write(depth.tobytes(order="C"))
        os.rename(pending, root / ident)
    finally:
        if pending.exists():
            (pending / "rgb.jpg").unlink(missing_ok=True)
            (pending / "depth.f32le").unlink(missing_ok=True)
            pending.rmdir()


@dataclass(frozen=True)
class Feedback:
    position: tuple[float, float, float]
    velocity: tuple[float, float, float]
    yaw_deg: float
    yaw_rate_deg_s: float
    position_stamp: int
    attitude_stamp: int

    @property
    def quiet(self):
        return math.hypot(*self.velocity) <= SPEED_TOL_MPS and abs(self.yaw_rate_deg_s) <= YAW_RATE_TOL_DEG_S


class VisionAlignment:
    """Pin the arbitrary Basalt LOCAL_FRD origin to PX4 NED once, at stationary hover."""

    def __init__(self):
        self.latest = self.local_from_vio = self.candidate = None

    def observe(self, stamp, position, orientation_wxyz):
        qw, qx, qy, qz = orientation_wxyz
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        matrix[:3, 3] = position
        self.latest = stamp, matrix
        return matrix

    @staticmethod
    def yaw(matrix):
        return math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))

    def agrees(self, local_from_vio, feedback, yaw_tolerance=10.):
        body = local_from_vio @ self.latest[1]
        return (math.dist(body[:3, 3], feedback.position) <= .40
                and abs(angle(self.yaw(body) - feedback.yaw_deg)) <= yaw_tolerance)

    def update(self, stamp, feedback):
        if self.latest is None or not 0 <= stamp - self.latest[0] <= VIO_NS:
            self.candidate = None
            return False
        if self.local_from_vio is not None:
            # PX4 ATTITUDE and Basalt have separate delivery latency; only
            # capture and the Basalt pose (not these checks) share a sample.
            return self.agrees(self.local_from_vio, feedback, 10. if feedback.quiet else 18.)
        if not feedback.quiet:
            self.candidate = None
            return False
        start, transform = self.candidate if self.candidate else (None, None)
        if start is None or not self.agrees(transform, feedback, 5.):
            _, body = self.latest
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_euler("z", angle(feedback.yaw_deg - self.yaw(body)),
                                                       degrees=True).as_matrix()
            transform[:3, 3] = np.asarray(feedback.position) - transform[:3, :3] @ body[:3, 3]
            self.candidate = stamp, transform
        elif stamp - start >= 500_000_000:
            self.local_from_vio = transform
            return True
        return False


class SitlMailbox:
    def __init__(self, path):
        self.root = path
        path.mkdir(mode=0o700 if os.name == "posix" else 0o777, exist_ok=False)
        (path / "frames").mkdir(mode=0o700 if os.name == "posix" else 0o777)
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rgbd")
        self.epoch = uuid4().hex
        self.stamp = self.last_status = 0
        self.mode = "starting"
        self.ready = self.pose_valid = self.action_authorized = self.confirmed = False
        self.feedback = self.origin = self.yaw_target = self.yaw_setpoint = None
        self.last_setpoint = self.stable_since = self.last_stable_sample = None
        self.fault = None
        self.result = dict(request_id=None, state=None, error=None)
        self.current = self.exposure = self.encoding = self.writer_job = None
        self.deadline_ns = self.wall_deadline_ns = 0
        self.seen_ids = set()
        self.alignment = VisionAlignment()
        self.publish(force=True)

    def publish(self, force=False):
        if force or self.stamp - self.last_status >= STATUS_NS:
            atomic_json(self.root / "status.json", dict(
                ready=self.ready, mode=self.mode, stamp_ns=self.stamp, pose_valid=self.pose_valid,
                pose_epoch=self.epoch, yaw_deg=self.feedback.yaw_deg if self.feedback else None,
                position_m=self.feedback.position if self.feedback else None,
                position_hold_confirmed=self.confirmed, action_authorized=self.action_authorized,
                wall_monotonic_ns=monotonic_ns(), fault=self.fault, **self.result,
            ))
            self.last_status = self.stamp

    def stop(self, reason=None):
        if self.mode in ("failsafe", "stopped"):
            return
        self.fault = reason
        self.mode = "failsafe" if reason else "stopped"
        self.ready = self.pose_valid = self.action_authorized = self.confirmed = False
        self.feedback = None
        self.epoch = uuid4().hex
        if self.current is not None:
            self.complete(error=reason or "SITL stopped")
        else:
            self.result = dict(request_id=None, state=None, error=None)
        self.publish(force=True)

    def close(self):
        try:
            self.stop()
        finally:
            self.writer.shutdown(wait=True, cancel_futures=True)

    def complete(self, *, error=None, **values):
        self.result = dict(request_id=self.current["id"], state="error" if error else "ok", error=error, **values)
        self.current = self.exposure = self.encoding = None

    def poll(self):
        req = read_request(self.root / "request.json")
        if req is None or req["id"] in self.seen_ids or (self.current is not None and req.get("op") != "hold"):
            return
        self.seen_ids.add(req["id"])
        operation = req.get("op")
        fields = {"capture": {"after_ns", "pose_epoch"}, "yaw": {"yaw_deg"}, "hold": set()}
        valid = isinstance(operation, str) and operation in fields and set(req) == fields[operation] | {"id", "op"}
        if not valid and self.current is not None:
            return  # A malformed hold must not silently discard an active yaw deadline.
        self.current, self.exposure, self.encoding = req, None, None
        self.result = dict(request_id=req["id"], state="pending", error=None)
        if not valid:
            self.complete(error="invalid SITL request")
            return
        if not self.action_authorized or (operation != "hold" and (not self.ready or self.mode != "airborne_hold")):
            self.complete(error="PX4 has not confirmed airborne position hold")
            return
        self.deadline_ns = self.stamp + (4 * SECOND if operation == "capture" else 5 * SECOND)
        # Isaac can run well below real time when it shares the host with inference.
        # Simulation deadlines still bound exposure and motion; wall time catches stalls.
        self.wall_deadline_ns = monotonic_ns() + 45 * SECOND
        if operation == "capture":
            after = req["after_ns"]
            if type(after) is not int or not 0 <= after <= self.stamp or req["pose_epoch"] != self.epoch:
                self.complete(error="invalid capture time or pose epoch")
        else:
            yaw = self.feedback.yaw_deg if operation == "hold" else req["yaw_deg"]
            if (type(yaw) not in (int, float) or not -360. <= yaw <= 360.
                    or abs(angle(yaw - self.feedback.yaw_deg)) > YAW_LIMIT_DEG):
                self.complete(error="yaw target exceeds allowed step")
                return
            self.yaw_target = angle(yaw)
            if operation == "hold":
                self.yaw_setpoint = self.yaw_target
            self.stable_since = self.last_stable_sample = None
            self.confirmed = False
            self.mode = "turning"

    def settle(self):
        feedback = self.feedback
        stable = (feedback.quiet and math.dist(feedback.position, self.origin) <= POSITION_TOL_M
                  and abs(angle(feedback.yaw_deg - self.yaw_target)) <= YAW_TOL_DEG)
        sample = min(feedback.position_stamp, feedback.attitude_stamp)
        if not stable:
            self.confirmed = False
            self.stable_since = self.last_stable_sample = None
        elif self.last_stable_sample is None or sample > self.last_stable_sample:
            if self.last_stable_sample is None or sample - self.last_stable_sample > FEEDBACK_NS:
                self.stable_since = sample
                self.confirmed = False
            self.last_stable_sample = sample
            if sample - self.stable_since >= SETTLE_NS:
                self.confirmed = True

    def update(self, *, stamp, feedback, offboard, origin, target_yaw):
        self.stamp, self.feedback, self.origin = stamp, feedback, origin
        if self.mode in ("failsafe", "stopped"):
            return
        if self.yaw_target is None and target_yaw is not None:
            self.yaw_target = self.yaw_setpoint = target_yaw
        aligned = self.alignment.update(stamp, feedback) if feedback and offboard else False
        self.pose_valid = self.action_authorized = aligned and origin is not None
        if self.ready and not self.action_authorized:
            self.stop("PX4 feedback, Offboard, or visual pose alignment lost")
            return
        if self.ready and math.dist(feedback.position, self.origin) > .55:
            self.stop("PX4 drifted out of position hold")
            return
        if self.current is not None and (stamp >= self.deadline_ns or monotonic_ns() >= self.wall_deadline_ns):
            if self.current["op"] == "capture":
                self.complete(error="capture did not produce an exact-time pose and images")
            else:
                self.stop("target did not settle")
                return
        if self.action_authorized:
            self.settle()
            if self.confirmed:
                self.ready = True
                self.mode = "airborne_hold"
                if self.current is not None and self.current["op"] in ("yaw", "hold"):
                    self.complete(finished_ns=stamp)
            elif self.ready:
                self.mode = "turning"
        if self.current is not None and self.current["op"] == "capture" and not self.confirmed:
            self.complete(error="position hold lost during capture")
        if self.encoding is not None:
            job, metadata = self.encoding
            if job.done():
                try:
                    job.result()
                except Exception:
                    self.complete(error="failed to write frame assets")
                else:
                    self.complete(frame=metadata)
        if stamp - self.last_status >= STATUS_NS:
            self.poll()
        self.publish()

    def setpoint(self):
        now = self.stamp
        elapsed = 0. if self.last_setpoint is None else (now - self.last_setpoint) / SECOND
        self.last_setpoint = now
        step = 45. * elapsed
        delta = angle(self.yaw_target - self.yaw_setpoint)
        self.yaw_setpoint = angle(self.yaw_setpoint + max(-step, min(step, delta)))
        return self.yaw_setpoint

    def wants_exposure(self, stamp):
        if (self.current is None or self.current.get("op") != "capture"
                or not self.confirmed or stamp <= self.current["after_ns"] or self.encoding is not None
                or (self.writer_job is not None and not self.writer_job.done())):
            return False
        # If Basalt skipped a state, retry on a later actual stereo exposure.
        return self.exposure is None or stamp - self.exposure[0] > VIO_NS

    def expose(self, stamp, rgb, depth, metadata, body_frd_from_color):
        self.exposure = stamp, rgb, depth, metadata, body_frd_from_color

    def observe_estimate(self, stamp, pos, quat):
        body_in_vio = self.alignment.observe(stamp, pos, quat)
        if self.exposure is None or stamp != self.exposure[0]:
            return
        if not (self.current and self.current["op"] == "capture" and self.confirmed and self.pose_valid):
            return
        ident = self.current["id"]
        _, rgb, depth, metadata, body_frd_from_color = self.exposure
        # Only this exact Basalt exposure pose may become frame geometry.
        pose = self.alignment.local_from_vio @ body_in_vio @ body_frd_from_color
        self.writer_job = self.writer.submit(write_frame, self.root / "frames", ident, rgb, depth)
        self.encoding = self.writer_job, dict(id=ident, stamp_ns=stamp, pose_epoch=self.epoch,
                                  camera_to_local=pose.tolist(), **metadata)
        self.exposure = None
