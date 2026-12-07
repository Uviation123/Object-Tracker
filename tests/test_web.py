import tempfile
import unittest
from pathlib import Path

from balltracker.web.service import JobError, check_video, random_throw_config


class RandomThrowTests(unittest.TestCase):
    def test_same_seed_same_path(self):
        self.assertEqual(random_throw_config(5).synthetic, random_throw_config(5).synthetic)

    def test_different_seeds_different_paths(self):
        a, b = random_throw_config(1).synthetic, random_throw_config(2).synthetic
        self.assertNotEqual((a.launch_speed_mps, a.launch_angle_deg), (b.launch_speed_mps, b.launch_angle_deg))

    def test_launch_stays_in_range(self):
        for seed in range(50):
            s = random_throw_config(seed).synthetic
            self.assertTrue(4.5 <= s.launch_speed_mps <= 7.5)
            self.assertTrue(35 <= s.launch_angle_deg <= 70)


class CheckVideoTests(unittest.TestCase):
    def test_garbage_file_is_rejected_politely(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.mp4"
            p.write_bytes(b"not a video")
            with self.assertRaises(JobError):
                check_video(p)


if __name__ == "__main__":
    unittest.main()


class TuningTests(unittest.TestCase):
    def test_tuning_changes_only_what_was_given(self):
        from balltracker.config import default_config
        from balltracker.web.service import Tuning, apply_tuning

        base = default_config()
        out = apply_tuning(base, Tuning(delay_ms=250, jerk_sigma=9))
        self.assertEqual(out.gimbal.delay_ms, 250)
        self.assertEqual(out.kalman.process_jerk_sigma, 9)
        self.assertEqual(out.gimbal.max_slew_dps, base.gimbal.max_slew_dps)
        self.assertEqual(out.kalman.meas_sigma_m, base.kalman.meas_sigma_m)
        self.assertIs(apply_tuning(base, None), base)

    def test_tuning_does_not_change_the_throw(self):
        from balltracker.web.service import Tuning, apply_tuning

        base = random_throw_config(8)
        self.assertEqual(apply_tuning(base, Tuning(delay_ms=300)).synthetic, base.synthetic)

    def test_parse_hit_rates(self):
        from balltracker.web.service import parse_hit_rates

        report = ("  chase    hit rate   0% of 259 frames | error mean  5.45, median  5.20, worst  8.70 deg\n"
                  "  predict  hit rate  69% of 259 frames | error mean  0.74, median  0.28, worst  6.59 deg\n")
        got = parse_hit_rates(report)
        self.assertEqual(got["chase"], {"hit_rate": 0.0, "median_deg": 5.2})
        self.assertEqual(got["predict"], {"hit_rate": 0.69, "median_deg": 0.28})
        self.assertEqual(parse_hit_rates("nothing here"), {})
