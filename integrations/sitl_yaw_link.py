"""PX4 pose feedback and Offboard setpoints over the existing private pseudo-terminal."""
from __future__ import annotations

import math
import os

from sitl_mailbox import Feedback, FEEDBACK_NS, angle


# The agent flies higher than the old tool's 1.2 m test, to see upper shelves.
TAKEOFF_ALT_M = 2.0
OLD_TAKEOFF = "param set MIS_TAKEOFF_ALT 1.2"


def make_link(base):
    class YawHoldLink(base):
        def __init__(self, cleanup, dialect, instance, bridge):
            super().__init__(cleanup, dialect, instance)
            self.bridge = bridge
            self.track = {}
            self.origin = self.prestream_ns = self.initial_yaw = None
            self.quiet_since = None
            self.reset_counter = None
            self.estimator_reset = False

        def startup(self, prepare, source):
            script = prepare(source, hover=True, command_device=self.device)
            marker = f"mavlink stream -d {self.device} -s LOCAL_POSITION_NED -r 20"
            if script.count(marker) != 1:
                raise RuntimeError("PX4 startup has no private command stream")
            if script.count(OLD_TAKEOFF) != 1:
                raise RuntimeError("PX4 startup does not set the expected takeoff altitude")
            script = script.replace(OLD_TAKEOFF, f"param set MIS_TAKEOFF_ALT {TAKEOFF_ALT_M}")
            names = (("ATTITUDE", 25), ("EXTENDED_SYS_STATE", 5), ("ESTIMATOR_STATUS", 5))
            streams = [f"mavlink stream -d {self.device} -s {name} -r {hz}" for name, hz in names]
            return script.replace(marker, "\n".join([marker, *streams]))

        def drain(self, now_us):
            for _ in range(16):
                try:
                    data = os.read(self.master, 16384)
                except BlockingIOError:
                    return
                if not data:
                    return
                for msg in self.rx.parse_buffer(data) or ():
                    if msg.get_srcSystem() != self.sysid or msg.get_srcComponent() != 1:
                        continue
                    kind = msg.get_type()
                    now = now_us * 1000
                    if kind == "LOCAL_POSITION_NED":
                        self.accept(kind, now, msg.time_boot_ms, (msg.x, msg.y, msg.z, msg.vx, msg.vy, msg.vz))
                    elif kind == "ATTITUDE":
                        self.accept(kind, now, msg.time_boot_ms, (msg.yaw, msg.yawspeed))
                    elif kind == "HEARTBEAT":
                        self.track[kind] = now, None, msg
                    elif kind == "EXTENDED_SYS_STATE":
                        self.track[kind] = now, None, msg.landed_state
                    elif kind == "ESTIMATOR_STATUS":
                        self.accept(kind, now, msg.time_usec, (msg.flags,))
                    elif kind == "ODOMETRY" and msg.estimator_type != self.dialect.MAV_ESTIMATOR_TYPE_VIO:
                        if msg.frame_id == self.dialect.MAV_FRAME_LOCAL_NED:
                            counter = msg.reset_counter
                            if self.reset_counter is not None and self.reset_counter != counter and self.bridge.ready:
                                self.estimator_reset = True
                            self.reset_counter = counter

        def accept(self, kind, received_ns, sample_stamp, values):
            prev = self.track.get(kind)
            if not all(map(math.isfinite, values)):
                self.track.pop(kind, None)
            elif prev is None or sample_stamp > prev[1]:
                self.track[kind] = received_ns, sample_stamp, values
            elif sample_stamp < prev[1] and self.bridge.ready:
                self.estimator_reset = True

        def current(self, kind, now, max_age):
            entry = self.track.get(kind)
            return entry if entry and 0 <= now - entry[0] <= max_age else None

        def update(self, stamp, now_us):
            now = now_us * 1000
            position = self.current("LOCAL_POSITION_NED", now, FEEDBACK_NS)
            attitude = self.current("ATTITUDE", now, FEEDBACK_NS)
            heartbeat = self.current("HEARTBEAT", now, 1_800_000_000)
            estimator = self.current("ESTIMATOR_STATUS", now, 800_000_000)
            in_air = self.current("EXTENDED_SYS_STATE", now, 800_000_000)
            feedback = None
            offboard = False
            if heartbeat:
                hb = heartbeat[2]
                offboard = (hb.custom_mode >> 16) & 0xff == 6
            if (position and attitude and heartbeat and estimator and in_air
                    and hb.base_mode & self.dialect.MAV_MODE_FLAG_SAFETY_ARMED
                    and hb.system_status == self.dialect.MAV_STATE_ACTIVE
                    and in_air[2] == self.dialect.MAV_LANDED_STATE_IN_AIR):
                flags = estimator[2][0]
                d = self.dialect
                horizontal = flags & (d.ESTIMATOR_POS_HORIZ_REL | d.ESTIMATOR_POS_HORIZ_ABS)
                if (horizontal and flags & d.ESTIMATOR_POS_VERT_ABS and flags & d.ESTIMATOR_ATTITUDE
                        and not flags & d.ESTIMATOR_CONST_POS_MODE):
                    pos, vel = position[2][:3], position[2][3:]
                    yaw, rate = attitude[2]
                    # Receipt dates use the Isaac sensor clock; the boot stamp
                    # gates repeats, not geometry or independent source latency.
                    feedback = Feedback(pos, vel, angle(math.degrees(yaw)), math.degrees(rate),
                                        stamp + position[0] - now, stamp + attitude[0] - now)
            if self.origin is None:
                if feedback and feedback.quiet:
                    sample = min(feedback.position_stamp, feedback.attitude_stamp)
                    if self.quiet_since is None:
                        self.quiet_since = sample
                    elif sample - self.quiet_since >= 400_000_000:
                        self.origin = feedback.position
                        self.initial_yaw = feedback.yaw_deg
                        self.prestream_ns = stamp
                else:
                    self.quiet_since = None
            if self.estimator_reset:
                self.bridge.stop("PX4 estimator epoch changed")
            self.bridge.update(stamp=stamp, feedback=feedback, offboard=offboard,
                               origin=self.origin, target_yaw=self.initial_yaw)

        def send_setpoint(self, now_us, position, yaw_deg):
            # In braking mode the position mask leaves zero NED velocity and
            # absolute yaw enabled. Otherwise PX4 tracks an absolute XYZ and yaw.
            mask = 0x09C7 if position is None else 0x09F8
            x, y, z = (0., 0., 0.) if position is None else position
            self.tx.set_position_target_local_ned_send(
                now_us // 1000, self.sysid, 1, self.dialect.MAV_FRAME_LOCAL_NED,
                mask, x, y, z, 0., 0., 0., 0., 0., 0., math.radians(yaw_deg), 0.)

    return YawHoldLink
