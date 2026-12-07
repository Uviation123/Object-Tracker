import unittest
from dataclasses import replace

from balltracker.config import default_config
from balltracker.radar.params import SPEED_OF_LIGHT, derive_params


class TestRadarParams(unittest.TestCase):
    def setUp(self):
        self.cfg = default_config().radar
        self.p = derive_params(self.cfg)

    def test_meets_requirements(self):
        self.assertGreaterEqual(self.p.max_range_m, 10.0)
        self.assertGreaterEqual(self.p.max_speed_mps, 25.0)

    def test_known_values(self):
        self.assertAlmostEqual(self.p.wavelength_m, SPEED_OF_LIGHT / 62e9)
        self.assertAlmostEqual(self.p.range_resolution_m, 0.0468, places=4)
        self.assertAlmostEqual(self.p.max_range_m, 12.0, places=1)
        self.assertAlmostEqual(self.p.speed_resolution_mps, 0.42, places=2)
        self.assertAlmostEqual(self.p.max_speed_mps, 26.9, places=1)

    def test_max_range_is_samples_times_resolution(self):
        self.assertAlmostEqual(self.p.max_range_m, self.cfg.n_samples * self.p.range_resolution_m)

    def test_max_speed_is_half_the_chirps_times_speed_resolution(self):
        self.assertAlmostEqual(self.p.max_speed_mps, self.cfg.n_chirps / 2 * self.p.speed_resolution_mps)

    def test_impossible_timing_rejected(self):
        with self.assertRaises(ValueError):
            derive_params(replace(self.cfg, sample_rate_hz=1e6))      # samples outlast the ramp
        with self.assertRaises(ValueError):
            derive_params(replace(self.cfg, chirp_period_s=30e-6))    # chirps overlap
        with self.assertRaises(ValueError):
            derive_params(replace(self.cfg, frame_rate_hz=200.0))     # frame too short


if __name__ == "__main__":
    unittest.main()
