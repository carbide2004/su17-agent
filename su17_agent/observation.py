"""Measure visible surfaces from a single registered RGB-D frame."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from io import BytesIO


_MAX_SIDE = 4096
_MAX_PIXELS = 1920 * 1080
_MAX_JPEG_BYTES = 16 * 1024 * 1024
_RIGID_TOL = 1e-6
_MIN_DEPTH_SAMPLES = 4
# SITL captures and mapped PX4 telemetry receipt times share the simulation clock.
MAX_HEADING_AGE_NS = 100_000_000

_Row = tuple[float, float, float, float]
_Transform = tuple[_Row, _Row, _Row, _Row]
_Point = tuple[float, float, float]
_PixelBounds = tuple[int, int, int, int]


class MeasurementError(ValueError):
    """The requested region does not support a reliable measurement."""


def _number(value: object, name: str) -> float:
    if type(value) not in (float, int):
        raise ValueError(f"{name} must be numeric")
    try:
        return float(value)
    except OverflowError:
        raise ValueError(f"{name} cannot be represented as a float") from None


def _rigid_transform(matrix: _Transform) -> _Transform:
    if not isinstance(matrix, tuple) or len(matrix) != 4 or any(
        not isinstance(row, tuple) or len(row) != 4 for row in matrix
    ):
        raise ValueError("camera_to_local must be a tuple of four 4-tuples")
    rows = tuple(tuple(_number(value, "camera_to_local entries") for value in row) for row in matrix)
    if not all(math.isfinite(value) for row in rows for value in row):
        raise ValueError("camera_to_local must be finite")
    if any(abs(value - expected) > _RIGID_TOL for value, expected in zip(rows[3], (0, 0, 0, 1))):
        raise ValueError("camera_to_local must have a homogeneous last row (0, 0, 0, 1)")
    for i in range(3):
        for j in range(i, 3):
            dot = sum(rows[i][k] * rows[j][k] for k in range(3))
            if not math.isclose(dot, float(i == j), rel_tol=0, abs_tol=_RIGID_TOL):
                raise ValueError("camera_to_local rotation must be orthonormal")
    (a, b, c, _), (d, e, f, _), (g, h, i, _) = rows[:3]
    determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if not math.isclose(determinant, 1, rel_tol=0, abs_tol=_RIGID_TOL):
        raise ValueError("camera_to_local rotation must have determinant +1")
    return rows[0], rows[1], rows[2], (0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True, slots=True)
class FrameHeading:
    """Measured PX4 yaw near exposure; the stamp is when telemetry arrived, not when it was sampled."""

    heading_deg: float
    attitude_received_ns: int
    camera_yaw_offset_deg: float

    def __post_init__(self) -> None:
        if type(self.attitude_received_ns) is not int or self.attitude_received_ns < 0:
            raise ValueError('invalid PX4 attitude receipt time')
        for name in ('heading_deg', 'camera_yaw_offset_deg'):
            value = _number(getattr(self, name), name)
            if not -180. <= value <= 180.:
                raise ValueError(f'invalid {name}')
            object.__setattr__(self, name, value)


@dataclass(frozen=True, slots=True)
class Frame:
    """One capture with registered, row-major Z depth in meters (NaN for missing).

    Pixel centers have integer pinhole coordinates. The camera axes point right,
    down, and forward. ``camera_to_local`` multiplies homogeneous column vectors;
    its translation is in meters and local XY is the gravity-horizontal plane.
    The caller must synchronize the capture and pose and register the depth to RGB.
    JPEG bytes are size-checked, not decoded or checked against the calibration.
    """

    id: str
    stamp_ns: int
    pose_epoch: str
    width: int
    height: int
    image_jpeg: bytes = field(repr=False)
    depth_m: tuple[float, ...] = field(repr=False)
    fx: float
    fy: float
    cx: float
    cy: float
    camera_to_local: _Transform
    px4_heading: FrameHeading | None = None

    def __post_init__(self) -> None:
        for name in ("id", "pose_epoch"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        if type(self.stamp_ns) is not int or self.stamp_ns < 0:
            raise ValueError("stamp_ns must be a nonnegative integer")
        if any(type(side) is not int or not 1 <= side <= _MAX_SIDE for side in (self.width, self.height)):
            raise ValueError(f"width and height must be integers from 1 to {_MAX_SIDE}")
        pixels = self.width * self.height
        if pixels > _MAX_PIXELS:
            raise ValueError(f"frame must contain at most {_MAX_PIXELS} pixels")
        if not isinstance(self.image_jpeg, bytes) or not 1 <= len(self.image_jpeg) <= _MAX_JPEG_BYTES:
            raise ValueError(f"image_jpeg must be bytes of length 1 to {_MAX_JPEG_BYTES}")
        if not isinstance(self.depth_m, tuple) or len(self.depth_m) != pixels:
            raise ValueError("depth_m must be a tuple of width * height samples")
        if any(type(z) is not float for z in self.depth_m):
            object.__setattr__(self, "depth_m", tuple(_number(z, "depth_m samples") for z in self.depth_m))
        for name, side in (("fx", None), ("fy", None), ("cx", self.width), ("cy", self.height)):
            value = _number(getattr(self, name), name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if side is None and value <= 0:
                raise ValueError(f"{name} must be positive")
            if side is not None and not -0.5 <= value <= side - 0.5:
                raise ValueError(f"{name} must be within the image extent")
            object.__setattr__(self, name, value)
        for side, focal, center in ((self.width, self.fx, self.cx), (self.height, self.fy, self.cy)):
            if not math.isfinite(max(center + 0.5, side - 0.5 - center) / focal):
                raise ValueError("intrinsics must produce finite camera rays across the image")
        object.__setattr__(self, "camera_to_local", _rigid_transform(self.camera_to_local))
        if self.px4_heading is not None and (
            not isinstance(self.px4_heading, FrameHeading)
            or not 0 <= self.stamp_ns - self.px4_heading.attitude_received_ns <= MAX_HEADING_AGE_NS
        ):
            raise ValueError('PX4 attitude receipt is not near and at or before the exposure')

    def horizontal_fov_offsets_deg(self) -> tuple[float, float]:
        """Angles from the optical axis to the left and right image edges."""
        return (math.degrees(math.atan2(-0.5 - self.cx, self.fx)),
                math.degrees(math.atan2(self.width - 0.5 - self.cx, self.fx)))

    @property
    def camera_hfov_deg(self) -> float:
        left, right = self.horizontal_fov_offsets_deg()
        return right - left

    def metadata(self) -> dict[str, object]:
        """Return JSON data sufficient to identify the capture and its geometry."""
        return {
            "frame_id": self.id,
            "stamp_ns": self.stamp_ns,
            "pose_epoch": self.pose_epoch,
            "width": self.width,
            "height": self.height,
            "intrinsics": {"fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy},
            "camera_to_local": [list(row) for row in self.camera_to_local],
            "camera_axes": ["right", "down", "forward"],
            "depth_convention": "camera_z_m",
            "local_horizontal_plane": "xy",
            **({"px4_heading": {
                "heading_deg": self.px4_heading.heading_deg,
                "attitude_received_ns": self.px4_heading.attitude_received_ns,
                "camera_yaw_offset_deg": self.px4_heading.camera_yaw_offset_deg,
            }} if self.px4_heading is not None else {}),
        }


def _region(frame: Frame, roi: list[float] | tuple[float, ...], label: str) -> tuple[list[float], _PixelBounds]:
    if not isinstance(roi, (list, tuple)) or len(roi) != 4:
        raise MeasurementError(f"{label}: expected [x1, y1, x2, y2]")
    try:
        coords = [_number(value, label) for value in roi]
    except ValueError as exc:
        raise MeasurementError(str(exc)) from None
    x1, y1, x2, y2 = coords
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise MeasurementError(f"{label}: expected ordered coordinates in [0, 1]")
    bounds = (
        math.ceil(x1 * frame.width - 0.5),
        math.ceil(y1 * frame.height - 0.5),
        math.ceil(x2 * frame.width - 0.5),
        math.ceil(y2 * frame.height - 0.5),
    )
    return coords, bounds


def crop_jpeg(frame: Frame, roi: list[float]) -> tuple[bytes, dict[str, object]]:
    """Make a display-only crop with bounds that map back to the original RGB-D."""
    coords, bounds = _region(frame, roi, 'roi')
    left, top, right, bottom = bounds
    if right - left < 2 or bottom - top < 2:
        raise ValueError('zoom needs at least two pixels per side')
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError:
        raise ValueError('zoom requires Pillow; the original frame is still available via review') from None
    width, height = right - left, bottom - top
    scale = min(4., max(1., 640. / max(width, height)))
    display_size = round(width * scale), round(height * scale)
    try:
        with Image.open(BytesIO(frame.image_jpeg), formats=['JPEG']) as source:
            if source.size != (frame.width, frame.height):
                raise ValueError('JPEG dimensions do not match the source RGB-D frame')
            crop = source.crop(bounds).convert('RGB')
            if crop.size != display_size:
                crop = crop.resize(display_size, getattr(Image, 'Resampling', Image).BILINEAR)
            output = BytesIO()
            crop.save(output, format='JPEG', quality=90)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise ValueError('source JPEG could not be decoded for zoom') from None
    return output.getvalue(), {
        'roi': coords, 'source_pixel_bounds': list(bounds),
        'source_normalized_bounds': [left / frame.width, top / frame.height,
                                     right / frame.width, bottom / frame.height],
        'display_width': display_size[0], 'display_height': display_size[1],
        'display_only': True,
    }


def _median_sorted(values: list[float], start: int, end: int) -> float:
    mid = (start + end) // 2
    if (end - start) % 2:
        return values[mid]
    lo, hi = values[mid - 1], values[mid]
    total = lo + hi
    return total / 2 if math.isfinite(total) else lo / 2 + hi / 2


def _foreground(depths: list[float], label: str) -> tuple[int, int]:
    # Ignore isolated nearer returns, but don't silently switch to background
    # if a closer layer has appreciable support and neither layer is dominant.
    start = 0
    min_layer = max(_MIN_DEPTH_SAMPLES, (len(depths) + 9) // 10)
    for end in range(1, len(depths) + 1):
        if end < len(depths) and depths[end] - depths[end - 1] <= max(0.05, 0.03 * depths[end - 1]):
            continue
        count = end - start
        if count < min_layer:
            start = end
            continue
        if 5 * count < 3 * len(depths):
            raise MeasurementError(f"{label}: ambiguous foreground depth layers")
        median = _median_sorted(depths, start, end)
        if depths[end - 1] - depths[start] > max(0.10, 0.10 * median):
            raise MeasurementError(f"{label}: foreground depth layer is too spread out")
        return start, end
    raise MeasurementError(f"{label}: no supported foreground depth layer")


def _measure_region(
    frame: Frame, coords: list[float], bounds: _PixelBounds, label: str,
) -> tuple[dict[str, object], _Point]:
    left, top, right, bottom = bounds
    pixel_count = (right - left) * (bottom - top)
    if pixel_count < _MIN_DEPTH_SAMPLES:
        raise MeasurementError(f"{label}: region covers fewer than {_MIN_DEPTH_SAMPLES} pixel centers")
    depths = []
    for v in range(top, bottom):
        offset = v * frame.width
        for u in range(left, right):
            z = frame.depth_m[offset + u]
            if z > 0 and math.isfinite(z):
                depths.append(z)
    if len(depths) < _MIN_DEPTH_SAMPLES or 2 * len(depths) < pixel_count:
        raise MeasurementError(f"{label}: insufficient valid depth coverage")
    depths.sort()
    start, end = _foreground(depths, label)
    low, high = depths[start], depths[end - 1]
    xs, ys = [], []
    for v in range(top, bottom):
        offset = v * frame.width
        ry = (v - frame.cy) / frame.fy
        for u in range(left, right):
            z = frame.depth_m[offset + u]
            if low <= z <= high:
                x, y = ((u - frame.cx) / frame.fx) * z, ry * z
                if not (math.isfinite(x) and math.isfinite(y)):
                    raise MeasurementError(f"{label}: camera coordinates are not finite")
                xs.append(x)
                ys.append(y)
    xs.sort()
    ys.sort()
    camera = (
        _median_sorted(xs, 0, len(xs)),
        _median_sorted(ys, 0, len(ys)),
        _median_sorted(depths, start, end),
    )
    x, y, z = camera
    a, b, c, _ = frame.camera_to_local
    local = tuple(row[0] * x + row[1] * y + row[2] * z + row[3] for row in (a, b, c))
    distance = math.hypot(*camera)
    if not (math.isfinite(distance) and all(math.isfinite(value) for value in local)):
        raise MeasurementError(f"{label}: measurement is not finite")
    return {
        "roi": coords,
        "range_m": distance,
        "bearing_deg": math.degrees(math.atan2(x, z)),
        "point_camera_m": list(camera),
        "point_local_m": list(local),
        "roi_pixel_count": pixel_count,
        "valid_depth_count": len(depths),
        "valid_depth_ratio": len(depths) / pixel_count,
        "foreground_depth_count": end - start,
        "foreground_depth_ratio": (end - start) / len(depths),
    }, camera


def measure(
    frame: Frame,
    roi: list[float] | tuple[float, ...],
    reference_roi: list[float] | tuple[float, ...] | None = None,
) -> dict[str, object]:
    """Estimate a visible foreground point, or raise :class:`MeasurementError`.

    ROIs use normalized image-edge coordinates, with pixel centers at
    ``((u + 0.5) / width, (v + 0.5) / height)`` and excluded right/bottom edges.
    A region needs at least four finite positive depths and 50% valid coverage.
    Sorted depths split at gaps greater than max(5 cm, 3% of the nearer Z).
    The nearest layer with at least four samples and 10% of valid samples must
    contain at least 60% of valid samples, with full Z spread no greater than
    max(10 cm, 10% of its median Z). Tighten the ROI if layers are ambiguous.

    The representative point is the componentwise median of back-projected
    foreground samples in camera coordinates. Range is its Euclidean distance
    from the camera center; bearing is atan2(right, forward), in degrees.
    Reference ROIs must sample disjoint pixels and pass the same quality checks.
    Ground separation is the distance between the XY projections of the two
    transformed median points, not a footprint, physical edge, or error bound.
    """
    if not isinstance(frame, Frame):
        raise MeasurementError("frame must be a validated Frame")
    coords, bounds = _region(frame, roi, "roi")
    if reference_roi is not None:
        ref_coords, ref_bounds = _region(frame, reference_roi, "reference_roi")
        if max(bounds[0], ref_bounds[0]) < min(bounds[2], ref_bounds[2]) and max(
            bounds[1], ref_bounds[1]
        ) < min(bounds[3], ref_bounds[3]):
            raise MeasurementError("roi and reference_roi must sample disjoint pixels")
    result, camera = _measure_region(frame, coords, bounds, "roi")
    result.update(frame_id=frame.id, stamp_ns=frame.stamp_ns, pose_epoch=frame.pose_epoch)
    if reference_roi is not None:
        reference, ref_camera = _measure_region(frame, ref_coords, ref_bounds, "reference_roi")
        # Translation cancels for a distance; subtracting in camera coordinates
        # avoids losing that distance when the local origin is very far away.
        delta = tuple(a - b for a, b in zip(camera, ref_camera))
        separation = math.hypot(*(sum(row[i] * delta[i] for i in range(3)) for row in frame.camera_to_local[:2]))
        if not math.isfinite(separation):
            raise MeasurementError("ground separation is not finite")
        result.update(
            reference=reference,
            ground_separation_m=separation,
            ground_separation_statistic="horizontal_distance_between_foreground_median_points",
        )
    return result
