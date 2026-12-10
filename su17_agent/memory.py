"""Domain-agnostic spatial and episodic scene memory (v2) derived from flight telemetry and VLM observations.

Design principles (inspired by 3D-Mem, Mem2Ego, and ReMEmbR, with zero extra visual models):
  1. Tracks compass/relative heading anchor and 8-octant 360-deg camera FOV coverage.
  2. Maintains a compact per-frame visual note ledger (`seen`) plus 3D landmarks from `range`
     (and a clean `record_landmark` hook for optional future external detectors).
  3. Dynamically projects stored sector snapshots and 3D landmarks into the aircraft's current
     egocentric heading/position (Global-to-Ego turn cues) on every status tick.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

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
MAX_LOGGED_FRAMES = 16
MAX_NOTES_PER_FRAME = 3
MAX_NOTE_CHARS = 16
MAX_LANDMARKS = 24


def compass_label(heading_deg: float) -> str:
    h = compass(heading_deg)
    idx = int(((h + 22.5) % 360.0) // 45.0)
    return COMPASS_OCTANTS[idx][0]


def relative_label(delta_deg: float) -> str:
    d = angle(delta_deg)
    best = min(RELATIVE_OCTANTS, key=lambda item: abs(angle(d - item[1])))
    return best[0]


def _ego_turn_cue(target_heading_deg: float, current_heading_deg: float | None) -> str | None:
    if current_heading_deg is None:
        return None
    delta = angle(target_heading_deg - current_heading_deg)
    if abs(delta) <= 18.0:
        return '正前'
    if delta > 0:
        return f'右转{round(delta):.0f}°'
    return f'左转{round(abs(delta)):.0f}°'


def _clean_notes(items: list[str] | tuple[str, ...]) -> list[str]:
    out: list[str] = []
    for raw in items:
        if not isinstance(raw, str):
            continue
        text = ' '.join(raw.split()).strip('，,、;；。 ')
        if not text:
            continue
        if len(text) > MAX_NOTE_CHARS:
            text = text[:MAX_NOTE_CHARS]
        if text not in out:
            out.append(text)
        if len(out) >= MAX_NOTES_PER_FRAME:
            break
    return out


@dataclass(frozen=True)
class ObservedFrame:
    frame_id: str
    heading_deg: float
    compass: str
    relative: str
    position_m: tuple[float, float, float] | None = None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class SpatialLandmark:
    label: str
    frame_id: str
    heading_deg: float
    position_m: tuple[float, float, float] | None = None
    point_local_m: tuple[float, float, float] | None = None
    range_m: float | None = None
    source: str = 'vlm'


class SpatialMemory:
    """Tracks compass/relative heading anchor, captured frame notes, 3D landmarks, and 360-deg coverage."""

    def __init__(self) -> None:
        self.origin_heading_deg: float | None = None
        self.origin_position_m: tuple[float, float, float] | None = None
        self.frames: list[ObservedFrame] = []
        self.landmarks: list[SpatialLandmark] = []
        self.latest_frame_id: str | None = None
        self._covered: set[str] = set()

    def anchor(self, heading_deg: float | None, position_m: tuple[float, float, float] | None) -> None:
        if self.origin_heading_deg is None and heading_deg is not None:
            self.origin_heading_deg = compass(heading_deg)
        if self.origin_position_m is None and position_m is not None:
            self.origin_position_m = tuple(float(v) for v in position_m)

    def _find_frame_index(self, frame_id: str | None) -> int | None:
        if not frame_id:
            return None
        for idx in range(len(self.frames) - 1, -1, -1):
            if self.frames[idx].frame_id == frame_id:
                return idx
        return None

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
        self.frames = [f for f in self.frames if f.frame_id != frame_id]
        self.frames.append(entry)
        if len(self.frames) > MAX_LOGGED_FRAMES:
            self.frames = self.frames[-MAX_LOGGED_FRAMES:]
        self.latest_frame_id = frame_id
        for label, center_deg in COMPASS_OCTANTS:
            if abs(angle(h - center_deg)) <= CAMERA_HALF_HFOV_DEG:
                self._covered.add(label)

    def record_landmark(
        self,
        label: str,
        frame_id: str,
        heading_deg: float,
        *,
        position_m: tuple[float, float, float] | None = None,
        point_local_m: tuple[float, float, float] | None = None,
        range_m: float | None = None,
        source: str = 'detector',
    ) -> None:
        """Store a semantic/3D landmark from VLM notes, depth range, or an optional external detector."""
        cleaned = _clean_notes([label])
        if not cleaned or not frame_id:
            return
        lbl = cleaned[0]
        pt = tuple(round(float(v), 2) for v in point_local_m) if point_local_m is not None else None
        pos = tuple(round(float(v), 2) for v in position_m) if position_m is not None else None
        lm = SpatialLandmark(
            label=lbl,
            frame_id=frame_id,
            heading_deg=compass(heading_deg),
            position_m=pos,
            point_local_m=pt,
            range_m=round(float(range_m), 2) if range_m is not None else None,
            source=source,
        )
        self.landmarks = [x for x in self.landmarks if not (x.frame_id == frame_id and x.label == lbl and x.source == source)]
        self.landmarks.append(lm)
        if len(self.landmarks) > MAX_LANDMARKS:
            self.landmarks = self.landmarks[-MAX_LANDMARKS:]

    def record_seen(self, items: list[str] | tuple[str, ...], frame_id: str | None = None) -> None:
        """Attach short visual object/sign tags emitted by the VLM to the latest captured frame."""
        cleaned = _clean_notes(items)
        if not cleaned:
            return
        idx = self._find_frame_index(frame_id or self.latest_frame_id)
        if idx is None:
            return
        frame = self.frames[idx]
        merged = list(frame.notes)
        for item in cleaned:
            if item not in merged:
                merged.append(item)
        merged = merged[:MAX_NOTES_PER_FRAME]
        self.frames[idx] = replace(frame, notes=tuple(merged))
        for item in cleaned:
            self.record_landmark(item, frame.frame_id, frame.heading_deg, position_m=frame.position_m, source='vlm')

    def record_range(
        self,
        frame_id: str | None,
        range_m: float,
        bearing_deg: float = 0.0,
        point_local_m: list[float] | tuple[float, float, float] | None = None,
        label: str | None = None,
    ) -> None:
        """Attach a verified 3D depth measurement to the corresponding frame's landmark record."""
        idx = self._find_frame_index(frame_id or self.latest_frame_id)
        if idx is None:
            return
        frame = self.frames[idx]
        ray_heading = compass(frame.heading_deg + float(bearing_deg))
        tag = label or (frame.notes[0] if frame.notes else f'测距点@{frame.frame_id}')
        pt = tuple(point_local_m) if isinstance(point_local_m, (list, tuple)) and len(point_local_m) == 3 else None
        self.record_landmark(
            tag,
            frame.frame_id,
            ray_heading,
            position_m=frame.position_m,
            point_local_m=pt,
            range_m=range_m,
            source='range',
        )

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

    def scan_summary(
        self,
        current_heading_deg: float | None = None,
        current_position_m: tuple[float, float, float] | None = None,
    ) -> dict | None:
        if not self.frames:
            return None
        uncovered = [label for label, _ in COMPASS_OCTANTS if label not in self._covered]

        # Sector-deduplicated Memory Snapshots (latest representative frame per compass octant,
        # preserving notes from earlier frames in the same sector if the newest frame has none).
        by_sector: dict[str, ObservedFrame] = {}
        sector_notes: dict[str, list[str]] = {}
        for f in self.frames:
            by_sector[f.compass] = f
            if f.notes:
                lst = sector_notes.setdefault(f.compass, [])
                for n in f.notes:
                    if n not in lst:
                        lst.append(n)

        # Map latest 3D/range landmark per frame_id for live Global-to-Ego distance/bearing projection.
        range_by_frame: dict[str, SpatialLandmark] = {}
        for lm in self.landmarks:
            if lm.source in ('range', 'detector') and (lm.point_local_m is not None or lm.range_m is not None):
                range_by_frame[lm.frame_id] = lm

        views: list[str] = []
        for f in by_sector.values():
            target_hdg = f.heading_deg
            dist_note = ''
            lm = range_by_frame.get(f.frame_id)
            if lm is not None:
                if lm.point_local_m is not None and current_position_m is not None:
                    dn = lm.point_local_m[0] - current_position_m[0]
                    de = lm.point_local_m[1] - current_position_m[1]
                    dd = lm.point_local_m[2] - current_position_m[2]
                    if math.hypot(dn, de) >= 0.25:
                        target_hdg = compass(math.degrees(math.atan2(de, dn)))
                    dist_note = f'~{math.sqrt(dn * dn + de * de + dd * dd):.1f}m'
                elif lm.range_m is not None:
                    target_hdg = lm.heading_deg
                    dist_note = f'~{lm.range_m:.1f}m'

            ego_cue = _ego_turn_cue(target_hdg, current_heading_deg)
            head_part = f'{f.frame_id}[{f.compass}{f.heading_deg:.0f}°'
            if ego_cue:
                head_part += f',{ego_cue}'
            if dist_note:
                head_part += f',{dist_note}'
            head_part += ']'
            notes = list(f.notes) or sector_notes.get(f.compass, [])[:MAX_NOTES_PER_FRAME]
            if notes:
                head_part += ':' + '/'.join(notes[:MAX_NOTES_PER_FRAME])
            views.append(head_part)

        summary = dict(
            covered=f'{len(self._covered)}/{len(COMPASS_OCTANTS)}',
            views=views,
        )
        if uncovered:
            summary['uncovered'] = uncovered
        return summary
