"""Tests for calibration without a yardstick: scale from clicked points, from the
ball's own size, and the small JSON file that stores it."""

import tempfile
import unittest
from pathlib import Path

from balltracker.calibration import (calibration_path, load_calibration, save_calibration,
                                     scale_from_ball, scale_from_points)


class TestScaleFromPoints(unittest.TestCase):
    def test_horizontal_and_diagonal(self):
        self.assertAlmostEqual(scale_from_points((100, 50), (400, 50), 0.5), 600.0)
        self.assertAlmostEqual(scale_from_points((0, 0), (300, 400), 1.0), 500.0)   # 3-4-5 triangle

    def test_order_of_points_does_not_matter(self):
        self.assertAlmostEqual(scale_from_points((400, 50), (100, 50), 0.5), 600.0)

    def test_bad_input_rejected(self):
        with self.assertRaises(ValueError):
            scale_from_points((5, 5), (5, 5), 1.0)
        with self.assertRaises(ValueError):
            scale_from_points((0, 0), (10, 0), 0.0)
        with self.assertRaises(ValueError):
            scale_from_points((0, 0), (10, 0), -1.0)


class TestScaleFromBall(unittest.TestCase):
    def test_uses_diameter_not_radius(self):
        self.assertAlmostEqual(scale_from_ball([10.0] * 5, 0.067), 20.0 / 0.067)

    def test_median_ignores_outliers(self):
        radii = [12.0, 12.0, 12.0, 12.0, 60.0]               # one bad blob
        self.assertAlmostEqual(scale_from_ball(radii, 0.1), 240.0)

    def test_even_count_averages_the_middle_two(self):
        self.assertAlmostEqual(scale_from_ball([10.0, 12.0], 0.1), 220.0)

    def test_bad_input_rejected(self):
        with self.assertRaises(ValueError):
            scale_from_ball([], 0.067)
        with self.assertRaises(ValueError):
            scale_from_ball([10.0], 0.0)


class TestFiles(unittest.TestCase):
    def test_path_is_named_after_the_video(self):
        self.assertEqual(calibration_path("data/videos/throw1.mp4", "x"), Path("x/throw1_calibration.json"))

    def test_round_trip_and_missing_file(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "sub" / "c.json"
            self.assertIsNone(load_calibration(f))
            save_calibration(f, 431.5, "points", reference_length_m=0.2794)
            self.assertAlmostEqual(load_calibration(f), 431.5)

    def test_corrupt_file_raises(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "c.json"
            f.write_text('{"px_per_m": -3}')
            with self.assertRaises(ValueError):
                load_calibration(f)


if __name__ == "__main__":
    unittest.main()
