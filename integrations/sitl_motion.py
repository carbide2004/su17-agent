"""PX4-relative motion bounds."""
from __future__ import annotations

from dataclasses import dataclass
import math


MOVE_LIMIT_M = .50
SETPOINT_SPEED_MPS = .25
SETPOINT_LEAD_M = .16
SETPOINT_DECEL_MPS2 = .14
MAX_SPEED_MPS = .42
MAX_OVERSHOOT_M = .15
MAX_CROSS_TRACK_M = .16
MAX_YAW_OVERSHOOT_DEG = 7.
DEPTH_MAX_AGE_NS = 220_000_000
DEPTH_PERIOD_NS = 80_000_000
DEPTH_WAIT_NS = 750_000_000
TURN_DEPTH_PERIOD_NS = 160_000_000  # While turning, only to fill the local map.


def angle(degrees):
    return (degrees + 180.) % 360. - 180.


def advance_move_setpoint(setpoint, target, measured, elapsed):
    delta = tuple(q - p for p, q in zip(setpoint, target))
    remaining = math.hypot(*delta)
    if not remaining:
        return target
    lead = sum((p - m) * d for p, m, d in zip(setpoint, measured, delta)) / remaining
    # The setpoint waited at the target while PX4 caught up in SITL. Keep it
    # closer to measured progress and slow down as the reference approaches.
    speed = min(SETPOINT_SPEED_MPS, math.sqrt(2. * SETPOINT_DECEL_MPS2 * remaining))
    step = min(speed * elapsed, max(0., SETPOINT_LEAD_M - lead))
    if remaining <= step:
        return target
    return tuple(p + d * (step / remaining) for p, d in zip(setpoint, delta))


@dataclass
class Motion:
    started_ns: int
    start: object
    target_position: tuple[float, float, float] | None
    target_yaw: float
    needs_depth: bool = False
    needs_range: str | None = None  # 'up' or 'down'.
    commanded: bool = False  # Whether any setpoint was sent toward the target.
    last_position_stamp: int = -1
    last_attitude_stamp: int = -1
    peak_speed_mps: float = 0.
    peak_overshoot_m: float = 0.
    peak_cross_track_m: float = 0.
    peak_yaw_overshoot_deg: float = 0.

    def sample(self, feedback):
        if feedback.position_stamp > self.last_position_stamp:
            self.last_position_stamp = feedback.position_stamp
            self.peak_speed_mps = max(self.peak_speed_mps, math.hypot(*feedback.velocity))
            if self.target_position is not None:
                delta = tuple(q - p for p, q in zip(self.start.position, self.target_position))
                travelled = tuple(q - p for p, q in zip(self.start.position, feedback.position))
                length = math.hypot(*delta)
                if length:
                    along = sum(p * q for p, q in zip(delta, travelled)) / length
                    self.peak_overshoot_m = max(self.peak_overshoot_m, along - length)
                    cross = math.hypot(*(p - along / length * q for p, q in zip(travelled, delta)))
                    self.peak_cross_track_m = max(self.peak_cross_track_m, cross)
        if feedback.attitude_stamp > self.last_attitude_stamp:
            self.last_attitude_stamp = feedback.attitude_stamp
            delta = angle(self.target_yaw - self.start.yaw_deg)
            travelled = angle(feedback.yaw_deg - self.start.yaw_deg)
            overshoot = math.copysign(1., delta) * travelled - abs(delta) if delta else abs(travelled)
            self.peak_yaw_overshoot_deg = max(self.peak_yaw_overshoot_deg, overshoot)

    def receipt(self, feedback):
        return dict(started_ns=self.started_ns, commanded=self.commanded, start_position_m=self.start.position,
                    target_position_m=self.target_position, end_position_m=feedback.position if feedback else None,
                    start_yaw_deg=self.start.yaw_deg, target_yaw_deg=self.target_yaw,
                    end_yaw_deg=feedback.yaw_deg if feedback else None,
                    peak_speed_mps=self.peak_speed_mps, peak_overshoot_m=self.peak_overshoot_m,
                    peak_cross_track_m=self.peak_cross_track_m,
                    peak_yaw_overshoot_deg=self.peak_yaw_overshoot_deg)
