"""Domain-agnostic spatial and episodic scene memory (v2) derived from flight telemetry and VLM observations.

Design principles (inspired by 3D-Mem, Mem2Ego, and ReMEmbR, with zero extra visual models):
  1. Tracks compass/relative heading anchor and 8-octant 360-deg camera FOV coverage.
  2. Maintains a compact per-frame visual note ledger (`seen`) plus 3D landmarks from `range`
     (and a clean `record_landmark` hook for optional future external detectors).
  3. Dynamically projects stored sector snapshots and 3D landmarks into the aircraft's current
     egocentric heading/position (Global-to-Ego turn cues) on every status tick.
"""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, replace
import json
import math
import re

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
MAX_HISTORY_VIEWS = 3
MAX_OBSERVATIONS = 64
MAX_HISTORY_CHARS = 700
IDENTIFIER = re.compile(r'[a-z]+(?:[-_][a-z0-9]+)+', re.IGNORECASE)
FRAME_REFERENCE = re.compile(r'(?<![a-z0-9_-])f\d+(?![a-z0-9_-])', re.IGNORECASE)
CONTINUATIONS = frozenset(('继续', '继续吧', '继续检查', '继续核查', '继续查它', '继续检查它', '检查它', '那个', '它'))


def _identifiers(text: str) -> set[str]:
    return {item.upper() for item in IDENTIFIER.findall(text)}


def _history_score(note: str, query: str) -> int:
    """Rank lexical candidates; the score is not visual confidence."""
    note, query = note.casefold(), query.casefold()
    query_ids = _identifiers(query)
    if query_ids:
        return 3 if query_ids.intersection(_identifiers(note)) else 0
    if len(note) >= 2 and note in query:
        return 2
    # Match the tail of a Chinese phrase (e.g. 叉车 in 黄色叉车), not just
    # a shared adjective like 黄色. This is a candidate heuristic, not identity.
    return int(any(part[-2:] in query for part in re.findall(r'[\u4e00-\u9fff]{2,}', note)))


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
    capture_call_id: str | None = None
    seen_call_ids: tuple[str | None, ...] = ()


@dataclass(frozen=True)
class TaskContext:
    task_id: str
    instruction: str
    question: str
    candidates: tuple[str, ...]
    selected_id: str | None = None
    selection_turn_id: str | None = None
    selection_source: str | None = None
    excluded_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class SpatialLandmark:
    label: str
    frame_id: str
    heading_deg: float
    position_m: tuple[float, float, float] | None = None
    point_local_m: tuple[float, float, float] | None = None
    range_m: float | None = None
    source: str = 'vlm'
    roi: tuple[float, ...] | None = None


class SpatialMemory:
    """Tracks compass/relative heading anchor, captured frame notes, 3D landmarks, and 360-deg coverage."""

    def __init__(self) -> None:
        self.origin_heading_deg: float | None = None
        self.origin_position_m: tuple[float, float, float] | None = None
        self.frames: list[ObservedFrame] = []
        self.landmarks: list[SpatialLandmark] = []
        self.latest_frame_id: str | None = None
        self._covered: set[str] = set()
        self._observations: dict[str, ObservedFrame] = {}
        self._task: TaskContext | None = None
        self._pose_epoch: str | None = None

    def synchronize_pose_epoch(self, pose_epoch: str | None) -> None:
        """A new local coordinate frame invalidates flight-local memory and task choices."""
        if pose_epoch is None:
            return
        if self._pose_epoch is not None and self._pose_epoch != pose_epoch:
            self.__init__()
        self._pose_epoch = pose_epoch

    def record_question(self, task_id: str, instruction: str, question: str) -> None:
        """Keep an unresolved question separately from visual evidence; candidates must be observed."""
        observed = set().union(*(_identifiers(note) for f in self._observations.values() for note in f.notes))
        candidates = tuple(sorted(_identifiers(question) & observed))[:8]
        # Repeated clarification must not turn "继续检查它" into the task's original goal.
        origin = self._task
        excluded = ()
        if origin is not None and (instruction.strip('。！!，, ') in CONTINUATIONS
                                   or _identifiers(instruction) <= set(origin.candidates)
                                   and bool(_identifiers(instruction))):
            task_id, instruction = origin.task_id, origin.instruction
            excluded = tuple(item for item in origin.excluded_ids if item in candidates)
        self._task = TaskContext(task_id, instruction[:160], question[:160], candidates, excluded_ids=excluded)

    def begin_turn(self, turn_id: str, instruction: str, source: str) -> None:
        """Carry only explicit candidate choices or a narrowly recognized continuation."""
        if self._task is None:
            return
        ids = _identifiers(instruction)
        message = instruction.strip().rstrip('。！! ')
        identifier = IDENTIFIER.pattern
        correction = re.fullmatch(r'(?:不是|不要|别选)\s*(' + identifier
                                  + r')\s*[,，、]?\s*(?:而是|改成|改查|改选|是|选)\s*('
                                  + identifier + r')', message, re.IGNORECASE)
        if correction:
            rejected, target = (value.upper() for value in correction.groups())
            if rejected != target and {rejected, target} <= set(self._task.candidates):
                excluded = (set(self._task.excluded_ids) | {rejected}) - {target}
                self._task = replace(self._task, selected_id=target, excluded_ids=tuple(sorted(excluded)),
                                     selection_turn_id=turn_id, selection_source=source)
                return
        rejection = re.fullmatch(r'(?:不要|不选|别选|不查)\s*(' + identifier + r')', message, re.IGNORECASE)
        if rejection and rejection.group(1).upper() in self._task.candidates:
            rejected = rejection.group(1).upper()
            self._task = replace(self._task, selected_id=None, selection_turn_id=None, selection_source=None,
                                 excluded_ids=tuple(sorted(set(self._task.excluded_ids) | {rejected})))
            return
        negative = any(word in instruction for word in ('不', '别', '取消', '放弃', '停止'))
        target = next(iter(ids)) if len(ids) == 1 else ''
        choice = (target in self._task.candidates and re.fullmatch(
            r'(?:请)?(?:选|选择|选中|检查|核查|查看|查|改查|改选|就选|我要检查|我选)?\s*'
            + re.escape(target) + r'(?:桶区|货架|区)?(?:吧|即可)?[。！! ]*', instruction.strip(), re.IGNORECASE))
        if choice and not negative:
            self._task = replace(self._task, selected_id=target,
                                 selection_turn_id=turn_id, selection_source=source,
                                 excluded_ids=tuple(item for item in self._task.excluded_ids if item != target))
        elif negative or ids:
            # Don't guess the positive side of a correction or keep a stale selection.
            self._task = None
        elif instruction.strip('。！!，, ') not in CONTINUATIONS:
            self._task = None

    def history_query(self, instruction: str) -> str:
        if self._task and self._task.selected_id and instruction.strip('。！!，, ') in CONTINUATIONS:
            return f'{instruction} {self._task.selected_id}'
        return instruction

    def task_summary(self) -> dict | None:
        if self._task is None:
            return None
        task = self._task
        summary = dict(task_id=task.task_id, instruction=task.instruction, question=task.question,
                       candidate_ids=[item for item in task.candidates if item not in task.excluded_ids])
        if task.excluded_ids:
            summary['excluded_ids'] = list(task.excluded_ids)
        if task.selected_id is not None:
            summary.update(selected_id=task.selected_id, selection_turn_id=task.selection_turn_id,
                           selection_source=task.selection_source)
        return summary

    def recall(self, query: str, *, available_frame_ids: Collection[str] | None = None,
               represented_notes: Collection[tuple[str, str]] = ()) -> list[dict]:
        """Return bounded source-backed candidates, preserving original observation order on ties."""
        if not query.strip():
            return []
        requested_frames = {ref.lower() for ref in FRAME_REFERENCE.findall(query)}
        excluded = set(self._task.excluded_ids) if self._task else set()
        candidates = []
        for age, frame in enumerate(reversed(self._observations.values())):
            by_frame = frame.frame_id.lower() in requested_frames
            if requested_frames and not by_frame:
                continue
            notes = [note for note in frame.notes
                     if (by_frame or (frame.compass, note) not in represented_notes)
                     and not (_identifiers(note) & excluded)
                     and (by_frame or _history_score(note, query))]
            if notes or by_frame:
                score = 4 if by_frame else max(_history_score(note, query) for note in notes)
                candidates.append((-score, age, frame, notes))
        known = set(represented_notes)
        history = []
        history_chars = 2
        for _, _, frame, notes in sorted(candidates, key=lambda item: item[:2]):
            by_frame = frame.frame_id.lower() in requested_frames
            notes = [note for note in notes if by_frame or (frame.compass, note) not in known]
            if not notes and not by_frame:
                continue
            entry = dict(frame_id=frame.frame_id, seen=notes)
            if frame.capture_call_id is not None:
                entry['capture_call_id'] = frame.capture_call_id
            calls = {note: call for note, call in zip(frame.notes, frame.seen_call_ids)
                     if note in notes and call is not None}
            if calls:
                entry['seen_call_ids'] = calls
            if available_frame_ids is not None:
                entry['image_available'] = frame.frame_id in available_frame_ids
            size = len(json.dumps(entry, ensure_ascii=False, separators=(',', ':'))) + bool(history)
            if history_chars + size > MAX_HISTORY_CHARS:
                continue
            history.append(entry)
            history_chars += size
            known.update((frame.compass, note) for note in notes)
            if len(history) >= MAX_HISTORY_VIEWS:
                break
        return history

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
        *,
        call_id: str | None = None,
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
            capture_call_id=call_id,
        )
        self.frames = [f for f in self.frames if f.frame_id != frame_id]
        # A replacement capture must not inherit geometry measured on the old image.
        self.landmarks = [lm for lm in self.landmarks if lm.frame_id != frame_id]
        self.frames.append(entry)
        self._observations.pop(frame_id, None)
        self._observations[frame_id] = entry
        while len(self._observations) > MAX_OBSERVATIONS:
            del self._observations[next(iter(self._observations))]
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
        roi: tuple[float, ...] | None = None,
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
            source=source, roi=roi,
        )
        self.landmarks = [x for x in self.landmarks
                          if (x.frame_id, x.label, x.source, x.roi) != (frame_id, lbl, source, roi)]
        self.landmarks.append(lm)
        if len(self.landmarks) > MAX_LANDMARKS:
            self.landmarks = self.landmarks[-MAX_LANDMARKS:]

    def record_seen(self, items: list[str] | tuple[str, ...], frame_id: str | None = None,
                    *, call_id: str | None = None) -> None:
        """Attach short visual object/sign tags emitted by the VLM to the latest captured frame."""
        cleaned = _clean_notes(items)
        if not cleaned:
            return
        ref = frame_id or self.latest_frame_id
        frame = self._observations.get(ref)
        if frame is None:
            return
        merged = list(frame.notes)
        calls = dict(zip(frame.notes, frame.seen_call_ids))
        for item in cleaned:
            if item not in merged:
                merged.append(item)
            if call_id is not None:
                calls[item] = call_id
        merged = merged[:MAX_NOTES_PER_FRAME]
        updated = replace(frame, notes=tuple(merged), seen_call_ids=tuple(calls.get(note) for note in merged))
        self._observations[ref] = updated
        idx = self._find_frame_index(ref)
        if idx is not None:
            self.frames[idx] = updated
        for item in cleaned:
            self.record_landmark(item, frame.frame_id, frame.heading_deg, position_m=frame.position_m, source='vlm')

    def record_range(
        self,
        frame_id: str | None,
        range_m: float,
        bearing_deg: float = 0.0,
        point_local_m: list[float] | tuple[float, float, float] | None = None,
        label: str | None = None,
        roi: list[float] | None = None,
    ) -> None:
        """Attach a verified 3D depth measurement to the corresponding frame's landmark record."""
        idx = self._find_frame_index(frame_id or self.latest_frame_id)
        if idx is None:
            return
        frame = self.frames[idx]
        ray_heading = compass(frame.heading_deg + float(bearing_deg))
        tag = label or '匿名测距点'
        pt = tuple(point_local_m) if isinstance(point_local_m, (list, tuple)) and len(point_local_m) == 3 else None
        self.record_landmark(
            tag,
            frame.frame_id,
            ray_heading,
            position_m=frame.position_m,
            point_local_m=pt,
            range_m=range_m,
            source='range', roi=tuple(roi) if roi is not None else None,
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
        *,
        available_frame_ids: Collection[str] | None = None,
        history_query: str = '',
    ) -> dict | None:
        """Summarize sector views and query-relevant historical frame references.

        Image availability describes the source cache, not the model's image window.
        Omit it when the caller does not provide the cache's current frame IDs.
        Empty or unmatched queries add no history to the status.
        """
        if not self.frames:
            return None
        uncovered = [label for label, _ in COMPASS_OCTANTS if label not in self._covered]

        # Keep the observation direction independent of individual measurement rays.
        by_sector = {f.compass: f for f in self.frames}
        views = []
        for f in by_sector.values():
            cue = _ego_turn_cue(f.heading_deg, current_heading_deg)
            view = f'{f.frame_id}[{f.compass}{f.heading_deg:.0f}°' + (f',{cue}' if cue else '') + ']'
            if f.notes:
                view += ':' + '/'.join(f.notes)
            views.append(view)

        # Current sector notes are already visible; query only additional source evidence.
        known_notes = {(f.compass, note) for f in by_sector.values() for note in f.notes}
        history = self.recall(history_query, available_frame_ids=available_frame_ids,
                              represented_notes=known_notes)

        points = []
        for lm in self.landmarks:
            if lm.source not in ('range', 'detector'):
                continue
            point = dict(frame_id=lm.frame_id, label=lm.label)
            if lm.roi is not None:
                point['roi'] = list(lm.roi)
            if lm.point_local_m is not None and current_position_m is not None:
                dn, de, dd = (v - c for v, c in zip(lm.point_local_m, current_position_m))
                point['distance_m'] = round(math.hypot(dn, de, dd), 2)
                if math.hypot(dn, de) >= .25:
                    point['turn'] = _ego_turn_cue(compass(math.degrees(math.atan2(de, dn))), current_heading_deg)
            elif lm.range_m is not None:
                point['original_range_m'] = lm.range_m
            else:
                continue
            points.append(point)

        summary = dict(
            covered=f'{len(self._covered)}/{len(COMPASS_OCTANTS)}',
            views=views,
        )
        if history:
            summary['history'] = history
        if points:
            summary['points'] = points[-8:]
        if uncovered:
            summary['uncovered'] = uncovered
        return summary
