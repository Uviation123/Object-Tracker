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
