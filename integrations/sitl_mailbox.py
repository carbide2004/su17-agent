"""Private RGB-D and measured-motion protocol for the local Isaac/PX4 run."""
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

from sitl_local_map import LocalMap
from sitl_motion import (DEPTH_MAX_AGE_NS, DEPTH_PERIOD_NS, DEPTH_WAIT_NS,
                         MAX_CROSS_TRACK_M, MAX_OVERSHOOT_M, MAX_SPEED_MPS, MAX_YAW_OVERSHOOT_DEG,
                         MOVE_LIMIT_M, Motion, TURN_DEPTH_PERIOD_NS, advance_move_setpoint, angle)
from sitl_rangefinder import RANGE_MAX_AGE_NS, RANGE_PERIOD_NS, vertical_clear


SECOND = 1_000_000_000
FEEDBACK_NS = 220_000_000
VIO_NS = 250_000_000
STATUS_NS = 40_000_000
SETTLE_NS = 350_000_000
WALL_STALL_NS = 5 * SECOND
YAW_LIMIT_DEG = 172.0  # 170 degree tool limit, plus a small telemetry sampling margin.
POSITION_TOL_M = .20
STOP_POSITION_TOL_M = .08
MOVE_POSITION_TOL_M = .04
SPEED_TOL_MPS = .18
MOTION_SPEED_TOL_MPS = .07
MOVE_SETTLE_SPEED_MPS = .035
MOVE_SETTLE_NS = 500_000_000
YAW_TOL_DEG = 3.
YAW_RATE_TOL_DEG_S = 5.
STOP_QUIET_NS = 160_000_000
HOLD_DRIFT_LIMIT_M = .35
HEIGHT_LIMIT_M = .35
# Body height above the takeoff point.
MAX_HEIGHT_M = 4.5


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
    def __init__(self, path, *, move_enabled=False):
        self.move_enabled = move_enabled
        self.cruise_down_m = None
        self.climb_range = None
        self.check_log = None
        self.root = path
        path.mkdir(mode=0o700 if os.name == "posix" else 0o777, exist_ok=False)
        (path / "frames").mkdir(mode=0o700 if os.name == "posix" else 0o777)
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rgbd")
        self.epoch = uuid4().hex
        self.stamp = self.last_status = 0
        self.mode = "starting"
        self.ready = self.pose_valid = self.action_authorized = self.confirmed = False
        self.feedback = self.position_target = self.position_setpoint = None
        self.yaw_target = self.yaw_setpoint = None
        self.last_setpoint = self.stable_since = self.last_stable_sample = None
        self.last_tick_wall_ns = monotonic_ns()
        self.motion = self.interrupted_motion = self.motion_error = None
        self.stop_latched = False
        self.landing_pending = False
        self.depth_pending = self.range_pending = self.depth_stamp = self.mapped_stamp = None
        self.local_map = LocalMap()
        self.depth_clear = False
        self.depth_check = None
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
                velocity_mps=self.feedback.velocity if self.feedback else None,
                yaw_rate_deg_s=self.feedback.yaw_rate_deg_s if self.feedback else None,
                hold_position_m=self.position_target if self.mode == 'airborne_hold' else None,
                hold_yaw_deg=self.yaw_target if self.mode == 'airborne_hold' else None,
                move_enabled=self.move_enabled and self.action_authorized,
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
        self.epoch = uuid4().hex
        if self.current is not None:
            self.complete(error=reason or 'SITL stopped', **self.motion_values())
        else:
            self.result = dict(request_id=None, state=None, error=None)
        self.feedback = None
        self.publish(force=True)

    def close(self):
        try:
            self.stop()
        finally:
            self.writer.shutdown(wait=True, cancel_futures=True)

    def motion_values(self):
        values = {}
        if self.motion is not None:
            values['motion'] = self.motion.receipt(self.feedback)
        sensed = [m for m in (self.motion, self.interrupted_motion and self.interrupted_motion[1]) if m]
        if self.depth_check is not None and any(m.needs_depth or m.needs_range for m in sensed):
            values['depth_check'] = self.depth_check
        if self.interrupted_motion is not None:
            ident, motion = self.interrupted_motion
            values['interrupted_request_id'] = ident
            values['interrupted_motion'] = motion.receipt(self.feedback)
        return values

    def complete(self, *, error=None, **values):
        self.result = dict(request_id=self.current['id'], state='error' if error else 'ok', error=error, **values)
        self.current = self.exposure = self.encoding = None
        self.motion = self.interrupted_motion = self.motion_error = None
        self.depth_pending = self.range_pending = None

    def reset_settle(self):
        self.stable_since = self.last_stable_sample = None
        self.confirmed = False

    def brake(self, error=None):
        # Zero velocity lets PX4 brake without pulling back toward an old XYZ.
        # Replace it with a fixed XYZ only after fresh feedback reports low speed.
        self.mode = 'stopping'
        self.motion_error = error
        self.stop_latched = False
        self.yaw_target = self.yaw_setpoint = self.feedback.yaw_deg
        self.deadline_ns = self.stamp + 5 * SECOND
        self.depth_pending = self.range_pending = None
        self.reset_settle()

    def begin_landing_hold(self):
        """Own the mailbox until shutdown. Brake through the normal confirmed stop path."""
        if self.landing_pending or not self.ready or not self.action_authorized:
            return
        self.landing_pending = True
        self._accept(dict(id=uuid4().hex, op='stop'))

    def poll(self):
        if self.landing_pending:
            return
        self._accept(read_request(self.root / 'request.json'))

    def _accept(self, req):
        if req is None or req['id'] in self.seen_ids:
            return
        operation = req.get('op')
        stop = operation == 'stop'
        if self.current is not None and not stop:
            return
        self.seen_ids.add(req['id'])
        fields = {'capture': {'after_ns', 'pose_epoch'}, 'yaw': {'yaw_deg', 'pose_epoch'}, 'stop': set(),
                  'move_body': {'front_m', 'pose_epoch'}, 'climb': {'up_m', 'pose_epoch'}}
        actual_fields = set(req) - {'id', 'op'}
        valid = isinstance(operation, str) and operation in fields and actual_fields == fields[operation]
        if not valid and self.current is not None:
            return  # A malformed stop must not discard an active action's deadline.
        if self.current is not None and self.motion is not None and self.interrupted_motion is None:
            self.interrupted_motion = self.current['id'], self.motion
        self.current, self.exposure, self.encoding = req, None, None
        self.result = dict(request_id=req['id'], state='pending', error=None)
        if not valid:
            self.complete(error='invalid SITL request')
            return
        if not self.action_authorized or (not stop and (not self.ready or self.mode != 'airborne_hold'
                or not self.confirmed or not self.feedback.quiet
                or math.dist(self.feedback.position, self.position_target) > POSITION_TOL_M
                or abs(angle(self.feedback.yaw_deg - self.yaw_target)) > YAW_TOL_DEG)):
            self.complete(error='PX4 has not confirmed airborne position hold')
            return
        if 'pose_epoch' in req and req['pose_epoch'] != self.epoch:
            self.complete(error='stale SITL pose epoch')
            return
        self.deadline_ns = self.stamp + (4 if operation == 'capture' else 9 if operation in ('move_body', 'climb') else 5) * SECOND
        if operation == 'capture':
            after = req['after_ns']
            if type(after) is not int or not 0 <= after <= self.stamp:
                self.complete(error='invalid capture time')
            return
        feedback = self.feedback
        if stop:
            self.motion = Motion(self.stamp, feedback, None, feedback.yaw_deg)
            self.motion.sample(feedback)
            self.brake()
            return
        if operation == 'move_body':
            self.start_move(req, feedback)
            return
        if operation == 'climb':
            self.start_climb(req, feedback)
            return
        yaw = req['yaw_deg']
        if (type(yaw) not in (int, float) or not -360. <= yaw <= 360.
                or abs(angle(yaw - feedback.yaw_deg)) > YAW_LIMIT_DEG):
            self.complete(error='yaw target exceeds allowed step')
            return
        self.yaw_target = angle(yaw)
        self.motion = Motion(self.stamp, feedback, self.position_target, self.yaw_target, commanded=True)
        self.motion.sample(feedback)
        self.deadline_ns = self.stamp + int((4. + abs(angle(yaw - feedback.yaw_deg)) / 30.) * SECOND)
        self.mode = 'turning'
        self.reset_settle()

    def start_move(self, req, feedback):
        if not self.move_enabled:
            self.complete(error='forward movement is disabled')
            return
        front = req['front_m']
        if type(front) not in (int, float) or not .02 <= front <= MOVE_LIMIT_M:
            self.complete(error='movement must be forward by 0.02 to 0.50 m')
            return
        if not self.still(feedback):
            return
        yaw = math.radians(feedback.yaw_deg)
        # Return to the height of the first hover or the last climb, so that small errors do not add up.
        target = (feedback.position[0] + front * math.cos(yaw), feedback.position[1] + front * math.sin(yaw),
                  self.cruise_down_m)
        self.prepare(Motion(self.stamp, feedback, target, feedback.yaw_deg, needs_depth=True))

    def still(self, feedback):
        if (math.hypot(*feedback.velocity) > MOTION_SPEED_TOL_MPS
                or math.dist(feedback.position, self.position_setpoint) > STOP_POSITION_TOL_M):
            self.complete(error='PX4 is not close enough to stationary position hold to begin movement')
            return False
        return True

    def prepare(self, motion):
        self.motion = motion
        motion.sample(self.feedback)
        self.reset_settle()
        self.depth_stamp = self.depth_check = None
        self.depth_clear = False
        self.yaw_target = self.yaw_setpoint = self.feedback.yaw_deg
        self.mode = 'checking_clearance'

    def start_climb(self, req, feedback):
        if not self.move_enabled:
            self.complete(error='vertical movement is disabled')
            return
        up = req['up_m']
        if type(up) not in (int, float) or not .02 <= abs(up) <= MOVE_LIMIT_M:
            self.complete(error='vertical movement must be 0.02 to 0.50 m up or down')
            return
        if not self.still(feedback):
            return
        n, e, d = feedback.position
        target = n, e, d - up
        if up > 0. and -target[2] > MAX_HEIGHT_M:
            self.complete(error=f'climb would exceed {MAX_HEIGHT_M} m above takeoff')
            return
        self.climb_range = d, target[2]
        self.prepare(Motion(self.stamp, feedback, target, feedback.yaw_deg, needs_range='up' if up > 0. else 'down'))

    def mark_stale(self):
        self.depth_check = dict(self.depth_check, reason='matched depth outside freshness window',
                                age_ns=self.stamp - self.depth_stamp)

    @property
    def check_max_age(self):
        return RANGE_MAX_AGE_NS if self.motion.needs_range else DEPTH_MAX_AGE_NS

    def depth_error(self):
        name = self.motion.needs_range + 'ward range' if self.motion.needs_range else 'forward clearance'
        return name + ' check failed: ' + self.depth_check['reason']

    def begin_move(self):
        self.motion.commanded = True
        self.position_target = self.motion.target_position
        self.mode = 'moving'

    def settled(self, stable, duration=SETTLE_NS):
        sample = min(self.feedback.position_stamp, self.feedback.attitude_stamp)
        if not stable:
            self.reset_settle()
        elif self.last_stable_sample is None or sample > self.last_stable_sample:
            if self.last_stable_sample is None or sample - self.last_stable_sample > FEEDBACK_NS:
                self.stable_since = sample
                self.confirmed = False
            self.last_stable_sample = sample
            if sample - self.stable_since >= duration:
                return True
        return False

    def finish_action(self):
        self.confirmed = True
        self.ready = True
        self.mode = 'airborne_hold'
        if self.climb_range is not None:
            self.cruise_down_m, self.climb_range = self.position_target[2], None
        if self.motion is not None:
            self.complete(error=self.motion_error, finished_ns=self.stamp, **self.motion_values())

    def advance_action(self):
        feedback, motion = self.feedback, self.motion
        if motion is not None:
            motion.sample(feedback)
        if self.interrupted_motion is not None:
            self.interrupted_motion[1].sample(feedback)
        if self.mode == 'checking_clearance':
            if (self.depth_stamp is not None and self.depth_clear
                    and 0 <= self.stamp - self.depth_stamp <= self.check_max_age):
                self.begin_move()
            elif self.depth_stamp is not None or self.stamp - motion.started_ns >= DEPTH_WAIT_NS:
                if self.depth_check is None:
                    self.depth_check = dict(reason='no measurement matched its exposure pose')
                elif self.depth_clear:
                    self.mark_stale()
                self.brake(self.depth_error())
            return
        if self.mode == 'moving':
            if ((motion.needs_depth or motion.needs_range)
                    and (not self.depth_clear or not 0 <= self.stamp - self.depth_stamp <= self.check_max_age)):
                if self.depth_clear:
                    self.mark_stale()
                self.brake(self.depth_error())
            elif motion.peak_speed_mps > MAX_SPEED_MPS:
                self.brake('PX4 exceeded relative movement speed limit')
            elif motion.peak_overshoot_m > MAX_OVERSHOOT_M or motion.peak_cross_track_m > MAX_CROSS_TRACK_M:
                self.brake('PX4 exceeded relative movement path limits')
            elif motion.peak_yaw_overshoot_deg > MAX_YAW_OVERSHOOT_DEG:
                self.brake('PX4 exceeded heading limit during relative movement')
        elif self.mode == 'turning' and motion.peak_yaw_overshoot_deg > MAX_YAW_OVERSHOOT_DEG:
            self.brake('PX4 exceeded yaw overshoot limit')
        if self.mode == 'stopping' and not self.stop_latched:
            if self.settled(math.hypot(*feedback.velocity) <= MOTION_SPEED_TOL_MPS
                            and abs(feedback.yaw_rate_deg_s) <= YAW_RATE_TOL_DEG_S, STOP_QUIET_NS):
                self.stop_latched = True
                self.position_target = self.position_setpoint = feedback.position
                self.yaw_target = self.yaw_setpoint = feedback.yaw_deg
                if motion.target_position is None:
                    motion.target_position, motion.target_yaw = feedback.position, feedback.yaw_deg
                self.reset_settle()
            return
        tolerance, speed_limit, duration = POSITION_TOL_M, SPEED_TOL_MPS, SETTLE_NS
        if self.mode == 'moving':
            # An unchanged measurement cannot satisfy a requested short move.
            axes = slice(None) if self.climb_range is not None else slice(2)
            tolerance = min(MOVE_POSITION_TOL_M,
                            math.dist(motion.start.position[axes], motion.target_position[axes]) / 2.)
            speed_limit, duration = MOVE_SETTLE_SPEED_MPS, MOVE_SETTLE_NS
        elif self.mode == 'stopping':
            tolerance, speed_limit = STOP_POSITION_TOL_M, MOTION_SPEED_TOL_MPS
        stable = (math.hypot(*feedback.velocity) <= speed_limit
                  and abs(feedback.yaw_rate_deg_s) <= YAW_RATE_TOL_DEG_S
                  and self.position_setpoint == self.position_target
                  and abs(angle(self.yaw_setpoint - self.yaw_target)) < 1e-6
                  and math.dist(feedback.position, self.position_target) <= tolerance
                  and abs(angle(feedback.yaw_deg - self.yaw_target)) <= YAW_TOL_DEG)
        if self.settled(stable, duration):
            self.finish_action()

    def update(self, *, stamp, feedback, offboard, origin, target_yaw):
        wall = monotonic_ns()
        if self.mode in ('failsafe', 'stopped'):
            return
        if self.ready and wall - self.last_tick_wall_ns >= WALL_STALL_NS:
            # A paused simulator cannot respond to a stop. Reject stale setpoints
            # as soon as the loop resumes; the client has a wall freshness limit.
            self.stop('SITL simulation clock stalled')
            return
        if stamp > self.stamp:
            self.last_tick_wall_ns = wall
        self.stamp, self.feedback = stamp, feedback
        if self.position_target is None and origin is not None:
            self.position_target = self.position_setpoint = origin
            self.cruise_down_m = origin[2]
        if self.yaw_target is None and target_yaw is not None:
            self.yaw_target = self.yaw_setpoint = target_yaw
        aligned = self.alignment.update(stamp, feedback) if feedback and offboard else False
        self.pose_valid = self.action_authorized = aligned and self.position_target is not None
        if self.ready and not self.action_authorized:
            self.stop('PX4 feedback, Offboard, or visual pose alignment lost')
            return
        if self.action_authorized:
            low, high = sorted(self.climb_range or (self.cruise_down_m, self.cruise_down_m))
            if not low - HEIGHT_LIMIT_M <= feedback.position[2] <= high + HEIGHT_LIMIT_M:
                self.stop('PX4 left its cruise height')
                return
            if (self.mode in ('airborne_hold', 'turning', 'checking_clearance')
                    and math.dist(feedback.position, self.position_target) > HOLD_DRIFT_LIMIT_M):
                self.stop('PX4 drifted out of position hold')
                return
        # Poll before evaluating a successful endpoint so stop wins over an
        # action that would otherwise be confirmed on the same simulation tick.
        if stamp - self.last_status >= STATUS_NS:
            self.poll()
        if self.current is not None and stamp >= self.deadline_ns:
            if self.current['op'] == 'capture':
                self.complete(error='capture did not produce an exact-time pose and images')
            elif self.mode == 'stopping' or not self.action_authorized:
                self.stop('PX4 did not confirm a stopped position')
                return
            else:
                self.brake('target did not settle')
        if self.action_authorized:
            self.advance_action()
        if self.current is not None and self.current['op'] == 'capture' and not self.confirmed:
            self.complete(error='position hold lost during capture')
        if self.encoding is not None:
            job, metadata = self.encoding
            if job.done():
                try:
                    job.result()
                except Exception:
                    self.complete(error='failed to write frame assets')
                else:
                    self.complete(frame=metadata)
        self.publish()

    def setpoint(self):
        now = self.stamp
        elapsed = 0. if self.last_setpoint is None else max(0., (now - self.last_setpoint) / SECOND)
        self.last_setpoint = now
        step = 45. * elapsed
        delta = angle(self.yaw_target - self.yaw_setpoint)
        self.yaw_setpoint = angle(self.yaw_setpoint + max(-step, min(step, delta)))
        if self.mode == 'moving':
            self.position_setpoint = advance_move_setpoint(self.position_setpoint, self.position_target,
                                                           self.feedback.position, elapsed)
        position = None if self.mode == 'stopping' and not self.stop_latched else self.position_setpoint
        return position, self.yaw_setpoint

    def wants_depth(self, stamp):
        if self.move_enabled and self.mode == 'turning':
            return ((self.mapped_stamp is None or stamp - self.mapped_stamp >= TURN_DEPTH_PERIOD_NS)
                    and (self.depth_pending is None or stamp - self.depth_pending[0] > DEPTH_MAX_AGE_NS))
        return (self.mode in ('checking_clearance', 'moving') and self.motion.needs_depth
                and (self.depth_stamp is None or stamp - self.depth_stamp >= DEPTH_PERIOD_NS)
                and (self.depth_pending is None or stamp - self.depth_pending[0] > DEPTH_MAX_AGE_NS))

    def wants_range(self, stamp):
        return (self.mode in ('checking_clearance', 'moving') and self.motion.needs_range
                and (self.depth_stamp is None or stamp - self.depth_stamp >= RANGE_PERIOD_NS)
                and (self.range_pending is None or stamp - self.range_pending[0] > RANGE_MAX_AGE_NS))

    def observe_range(self, stamp, distance):
        self.range_pending = stamp, distance

    def record_check(self):
        if self.check_log is not None and self.current is not None:
            check = self.depth_check
            self.check_log.writerow([
                check['stamp_ns'], self.stamp, self.current['id'], self.mode,
                self.motion.needs_range + '_rangefinder' if self.motion.needs_range else 'depth', int(self.depth_clear), check['reason'],
                check.get('nearest_m', ''), *self.feedback.position,
                *(check.get(k, '') for k in ('occupied', 'unconfirmed', 'visible', 'unseen', 'total'))])

    def observe_depth(self, stamp, depth, intrinsics, body_from_camera):
        self.depth_pending = stamp, depth, intrinsics, body_from_camera

    def depth_unavailable(self, stamp):
        self.depth_pending = None
        if self.motion is None or not self.motion.needs_depth:
            return  # It was only for the map.
        self.depth_stamp, self.depth_clear = stamp, False
        self.depth_check = dict(stamp_ns=stamp, reason='depth buffer unavailable')
        self.record_check()

    def wants_exposure(self, stamp):
        if (self.current is None or self.current.get("op") != "capture"
                or not self.confirmed or stamp <= self.current["after_ns"] or self.encoding is not None
                or (self.writer_job is not None and not self.writer_job.done())):
            return False
        # If Basalt skipped a state, retry on a later actual stereo exposure.
        return self.exposure is None or stamp - self.exposure[0] > VIO_NS

    def expose(self, stamp, rgb, depth, metadata, body_frd_from_color):
        self.exposure = stamp, rgb, depth, metadata, body_frd_from_color

    def map_depth(self, stamp, depth, intrinsics, camera_in_vio):
        self.mapped_stamp = stamp
        self.local_map.integrate(depth, intrinsics, self.alignment.local_from_vio @ camera_in_vio, self.feedback.position)

    def observe_estimate(self, stamp, pos, quat):
        body_in_vio = self.alignment.observe(stamp, pos, quat)
        if self.depth_pending is not None and stamp == self.depth_pending[0] and self.motion is not None:
            _, depth, intrinsics, body_from_camera = self.depth_pending
            self.depth_pending = None
            self.map_depth(stamp, depth, intrinsics, body_in_vio @ body_from_camera)
            if self.motion.needs_depth:
                self.depth_stamp = stamp
                self.depth_clear, check = self.local_map.forward_clear(
                    self.feedback.position, self.motion.start.position, self.motion.target_position)
                self.depth_check = dict(check, stamp_ns=stamp)
                self.record_check()
        if self.range_pending is not None and stamp == self.range_pending[0] and self.motion is not None:
            _, distance = self.range_pending
            self.range_pending = None
            self.depth_stamp = stamp
            # Both beams lie on the body vertical axis, so they share one tilt.
            upright = (self.alignment.local_from_vio @ body_in_vio)[2, 2]
            remaining = abs(self.feedback.position[2] - self.motion.target_position[2])
            self.depth_clear, check = vertical_clear(self.motion.needs_range, distance, upright, remaining)
            self.depth_check = dict(check, stamp_ns=stamp)
            self.record_check()
        if self.exposure is None or stamp != self.exposure[0]:
            return
        if not (self.current and self.current["op"] == "capture" and self.confirmed and self.pose_valid):
            return
        ident = self.current["id"]
        _, rgb, depth, metadata, body_frd_from_color = self.exposure
        if self.move_enabled:
            self.map_depth(stamp, depth, metadata, body_in_vio @ body_frd_from_color)
        # Only this exact Basalt exposure pose may become frame geometry.
        pose = self.alignment.local_from_vio @ body_in_vio @ body_frd_from_color
        self.writer_job = self.writer.submit(write_frame, self.root / "frames", ident, rgb, depth)
        self.encoding = self.writer_job, dict(id=ident, stamp_ns=stamp, pose_epoch=self.epoch,
                                  camera_to_local=pose.tolist(), **metadata)
        self.exposure = None
