"""Domain-agnostic spatial and observation memory derived purely from flight telemetry."""
from __future__ import annotations

from dataclasses import dataclass

from .tools import angle, compass

COMPASS_OCTANTS = (
    ('北', 0.0),
    ('东北', 45.0),
    ('东', 90.0),
    ('东南', 135.0),
    ('南', 180.0),
    ('西南', 225.0),
    ('西', 270.0),
    ('西北', 315.0),
)
RELATIVE_OCTANTS = (
    ('正前', 0.0),
    ('右前', 45.0),
    ('右侧', 90.0),
    ('右后', 135.0),
    ('正后', 180.0),
    ('左后', -135.0),
    ('左侧', -90.0),
    ('左前', -45.0),
)
# Nominal horizontal half-FOV of the forward RGB-D camera (~69 deg full HFOV).
CAMERA_HALF_HFOV_DEG = 34.5
MAX_LOGGED_FRAMES = 12


def compass_label(heading_deg: float) -> str:
    h = compass(heading_deg)
    idx = int(((h + 22.5) % 360.0) // 45.0)
    return COMPASS_OCTANTS[idx][0]


def relative_label(delta_deg: float) -> str:
    d = angle(delta_deg)
    best = min(RELATIVE_OCTANTS, key=lambda item: abs(angle(d - item[1])))
    return best[0]


@dataclass(frozen=True)
class ObservedFrame:
    frame_id: str
    heading_deg: float
    compass: str
    relative: str
    position_m: tuple[float, float, float] | None = None


class SpatialMemory:
    """Tracks compass/relative heading anchor, captured frame directions, and 360-deg horizon coverage."""

    def __init__(self) -> None:
        self.origin_heading_deg: float | None = None
        self.origin_position_m: tuple[float, float, float] | None = None
        self.frames: list[ObservedFrame] = []
        self._covered: set[str] = set()

    def anchor(self, heading_deg: float | None, position_m: tuple[float, float, float] | None) -> None:
        if self.origin_heading_deg is None and heading_deg is not None:
            self.origin_heading_deg = compass(heading_deg)
        if self.origin_position_m is None and position_m is not None:
            self.origin_position_m = tuple(float(v) for v in position_m)

    def record_capture(
        self,
        frame_id: str,
        heading_deg: float | None,
        position_m: tuple[float, float, float] | None = None,
    ) -> None:
        if not frame_id or heading_deg is None:
            return
        self.anchor(heading_deg, position_m)
        h = compass(heading_deg)
        rel = angle(h - self.origin_heading_deg) if self.origin_heading_deg is not None else 0.0
        entry = ObservedFrame(
            frame_id=frame_id,
            heading_deg=h,
            compass=compass_label(h),
            relative=relative_label(rel),
            position_m=tuple(round(float(v), 2) for v in position_m) if position_m is not None else None,
        )
        # Replace if same frame_id somehow re-recorded; keep bounded chronological list.
        self.frames = [f for f in self.frames if f.frame_id != frame_id]
        self.frames.append(entry)
        if len(self.frames) > MAX_LOGGED_FRAMES:
            self.frames = self.frames[-MAX_LOGGED_FRAMES:]
        for label, center_deg in COMPASS_OCTANTS:
            if abs(angle(h - center_deg)) <= CAMERA_HALF_HFOV_DEG:
                self._covered.add(label)

    def facing_summary(self, heading_deg: float | None) -> str | None:
        if heading_deg is None:
            return None
        h = compass(heading_deg)
        c_lbl = compass_label(h)
        if self.origin_heading_deg is None:
            return f'{c_lbl}({h:.0f}°)'
        rel = angle(h - self.origin_heading_deg)
        r_lbl = relative_label(rel)
        if abs(rel) < 5.0:
            return f'{c_lbl}({h:.0f}°,相对初始{r_lbl})'
        return f'{c_lbl}({h:.0f}°,相对初始{r_lbl}{rel:+.0f}°)'

    def scan_summary(self) -> dict | None:
        if not self.frames:
            return None
        uncovered = [label for label, _ in COMPASS_OCTANTS if label not in self._covered]
        summary = dict(
            frames=[f'{f.frame_id}:{f.compass}{f.heading_deg:.0f}°({f.relative})' for f in self.frames[-8:]],
            covered=f'{len(self._covered)}/{len(COMPASS_OCTANTS)}',
        )
        if uncovered:
            summary['uncovered'] = uncovered
        return summary
