from dataclasses import FrozenInstanceError, replace
from io import BytesIO
import json
import math
import unittest

from su17_agent.observation import Frame, MeasurementError, crop_jpeg, measure


# Map camera right/down/forward to local Y/Z/X with a translated origin.
CAMERA_TO_LOCAL = ((0, 0, 1, 10), (1, 0, 0, -4), (0, 1, 0, 1), (0, 0, 0, 1))
FULL = [0, 0, 1, 1]


def make_frame(depths=None, **kwargs):
    return Frame(**{
        "id": "f1",
        "stamp_ns": 123,
        "pose_epoch": "p1",
        "width": 4,
        "height": 4,
        "image_jpeg": b"jpeg fixture",
        "depth_m": tuple(depths) if depths is not None else (2.0,) * 16,
        "fx": 4.0,
        "fy": 4.0,
        "cx": 1.5,
        "cy": 1.5,
        "camera_to_local": CAMERA_TO_LOCAL,
    } | kwargs)


class FrameTests(unittest.TestCase):
    def test_frozen_and_metadata_excludes_payloads(self):
        frame = make_frame()
        with self.assertRaises(FrozenInstanceError):
            frame.width = 5
        info = frame.metadata()
        self.assertEqual((info["frame_id"], info["stamp_ns"], info["pose_epoch"]), ("f1", 123, "p1"))
        self.assertEqual(info["intrinsics"], {"fx": 4, "fy": 4, "cx": 1.5, "cy": 1.5})
        self.assertNotIn("image_jpeg", info)
        self.assertNotIn("depth_m", info)
        self.assertEqual(info, json.loads(json.dumps(info, allow_nan=False)))
        info["camera_to_local"][0][3] = 0
        self.assertEqual(frame.camera_to_local[0][3], 10)

    def test_rejects_invalid_fields_sizes_and_intrinsics(self):
        cases = [
            {"id": " "},
            {"pose_epoch": ""},
            {"stamp_ns": -1},
            {"stamp_ns": True},
            {"width": False},
            {"width": 4097},
            {"width": 1920, "height": 1081},
            {"image_jpeg": b""},
            {"image_jpeg": bytearray(b"x")},
            {"depth_m": [2.0] * 16},
            {"depth_m": (2.0,) * 15},
            {"depth_m": (None,) * 16},
            {"fx": 0},
            {"fx": 5e-324},
            {"fy": math.inf},
            {"cx": math.nan},
            {"cy": 4.0},
        ]
        for fields in cases:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                make_frame(**fields)

    def test_rejects_nonrigid_transforms(self):
        for transform in (
            CAMERA_TO_LOCAL[:3],
            ((0, 0, 2, 10),) + CAMERA_TO_LOCAL[1:],
            ((0, 0, -1, 10),) + CAMERA_TO_LOCAL[1:],
            ((0, 0, 1, math.inf),) + CAMERA_TO_LOCAL[1:],
            CAMERA_TO_LOCAL[:3] + ((0, 1, 0, 1),),
        ):
            with self.subTest(transform=transform), self.assertRaises(ValueError):
                make_frame(camera_to_local=transform)


class ZoomTests(unittest.TestCase):
    def test_crop_reports_exact_source_bounds_without_changing_frame(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest('zoom requires Pillow')
        source = BytesIO()
        Image.new('RGB', (4, 4), 'blue').save(source, format='JPEG')
        frame = make_frame(image_jpeg=source.getvalue())
        zoomed, meta = crop_jpeg(frame, [0.2, 0.25, .8, .75])
        self.assertEqual(meta['source_pixel_bounds'], [1, 1, 3, 3])
        self.assertEqual(meta['source_normalized_bounds'], [.25, .25, .75, .75])
        self.assertTrue(meta['display_only'])
        with Image.open(BytesIO(zoomed)) as crop:
            self.assertEqual(crop.size, (8, 8))
        self.assertEqual(frame.image_jpeg, source.getvalue())
        with self.assertRaisesRegex(ValueError, 'two pixels'):
            crop_jpeg(frame, [0, 0, .2, .2])


class MeasureTests(unittest.TestCase):
    def test_centered_surface_uses_camera_z(self):
        result = measure(make_frame(), FULL)
        self.assertEqual((result["frame_id"], result["stamp_ns"], result["pose_epoch"]), ("f1", 123, "p1"))
        self.assertEqual(result["point_camera_m"], [0, 0, 2])
        self.assertEqual(result["point_local_m"], [12, -4, 1])
        self.assertEqual(result["range_m"], 2)
        self.assertEqual(result["bearing_deg"], 0)
        self.assertEqual(result["valid_depth_ratio"], 1)
        self.assertNotIn("ground_separation_m", result)
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))

    def test_lateral_sign_and_pose_at_capture(self):
        frame = make_frame()
        right = measure(frame, [0.5, 0, 1, 1])
        left = measure(frame, [0, 0, 0.5, 1])
        self.assertEqual(right["point_camera_m"], [0.5, 0, 2])
        self.assertEqual(right["point_local_m"], [12, -3.5, 1])
        self.assertAlmostEqual(right["range_m"], math.sqrt(4.25))
        self.assertAlmostEqual(right["bearing_deg"], math.degrees(math.atan(0.25)))
        self.assertAlmostEqual(left["bearing_deg"], -right["bearing_deg"])

    def test_rejects_sparse_invalid_ambiguous_and_spread_depth(self):
        cases = [
            ((math.nan, math.inf, -math.inf, 0, -1) * 3 + (2,), "insufficient valid depth"),
            ((2,) * 7 + (math.nan,) * 9, "insufficient valid depth"),
            ((2,) * 8 + (6,) * 8, "ambiguous foreground"),
            ((2,) * 4 + (6,) * 12, "ambiguous foreground"),
            (tuple(2 + i * 0.04 for i in range(16)), "too spread out"),
        ]
        for depths, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(MeasurementError, error):
                measure(make_frame(depths), FULL)

    def test_foreground_ignores_isolated_nearer_and_farther_returns(self):
        frame = make_frame((0.2, 2.0, 2.0, 8.0,
                            2.0, 2.0, 2.0, 2.0,
                            2.0, 2.0, 2.0, 2.0,
                            math.nan, 8.0, math.inf, -1))
        result = measure(frame, FULL)
        self.assertEqual(result["point_camera_m"], [0, -0.25, 2])
        self.assertEqual(result["valid_depth_count"], 13)
        self.assertEqual(result["valid_depth_ratio"], 13 / 16)
        self.assertEqual(result["foreground_depth_count"], 10)
        self.assertEqual(result["foreground_depth_ratio"], 10 / 13)

    def test_rejects_malformed_and_too_small_rois(self):
        for roi in (None, "abcd", [0, 1], [0, 0, -1, 1], [0, 0, 0, 1], [0, 0, 1.1, 1],
                    [0, 0, 1, True], [0, 0, 1, math.nan], [0, 0, 0.3, 0.3]):
            with self.subTest(roi=roi), self.assertRaises(MeasurementError):
                measure(make_frame(), roi)

    def test_edges_are_half_open_in_normalized_pixel_centers(self):
        result = measure(make_frame(), [0.125, 0, 0.375, 1])
        self.assertEqual(result["roi_pixel_count"], 4)
        self.assertEqual(result["point_camera_m"], [-0.75, 0, 2])

    def test_nonfinite_geometry_never_reaches_json(self):
        frame = make_frame((1.7e308,) * 16, fx=0.5)
        with self.assertRaisesRegex(MeasurementError, "not finite"):
            measure(frame, FULL)

    def test_reference_separation_projects_median_points_to_local_xy(self):
        frame = make_frame((2, 2, 4, 4) * 4)
        result = measure(frame, [0, 0, 0.5, 0.5], [0.5, 0.5, 1, 1])
        self.assertEqual(result["point_local_m"], [12, -4.5, 0.5])
        self.assertEqual(result["reference"]["point_local_m"], [14, -3, 2])
        self.assertAlmostEqual(result["ground_separation_m"], 2.5)
        self.assertEqual(result["ground_separation_statistic"], "horizontal_distance_between_foreground_median_points")
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))

    def test_reference_separation_is_invariant_to_local_translation(self):
        transform = ((0, 0, 1, 1e20), (1, 0, 0, 1e20), (0, 1, 0, 1e20), (0, 0, 0, 1))
        frame = make_frame((2, 2, 4, 4) * 4, camera_to_local=transform)
        result = measure(frame, [0, 0, 0.5, 0.5], [0.5, 0.5, 1, 1])
        self.assertAlmostEqual(result["ground_separation_m"], 2.5)

    def test_reference_requires_disjoint_pixels_and_quality(self):
        frame = make_frame()
        with self.assertRaisesRegex(MeasurementError, "disjoint"):
            measure(frame, FULL, FULL)
        bad_reference = replace(frame, depth_m=(2.0, 2.0, math.nan, math.nan) * 4)
        with self.assertRaisesRegex(MeasurementError, "reference_roi: insufficient valid depth"):
            measure(bad_reference, [0, 0, 0.5, 1], [0.5, 0, 1, 1])


if __name__ == "__main__":
    unittest.main()
