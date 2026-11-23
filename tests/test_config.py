"""Smoke tests: the package imports, config is sane, CLI overrides work."""

import unittest

from balltracker.__main__ import apply_overrides, build_parser
from balltracker.config import YARDSTICK_LENGTH_M, default_config


class TestConfig(unittest.TestCase):
    def test_defaults_are_sane(self):
        cfg = default_config()
        self.assertAlmostEqual(YARDSTICK_LENGTH_M, 36 * 0.0254)
        self.assertGreater(cfg.gimbal.max_slew_dps, 0)
        self.assertLessEqual(cfg.aiming.min_lookahead_ms, cfg.aiming.max_lookahead_ms)
        for lo, hi in zip(cfg.detection.hsv_lower, cfg.detection.hsv_upper):
            self.assertLessEqual(lo, hi)

    def test_default_config_is_independent_each_call(self):
        a, b = default_config(), default_config()
        a.gimbal.delay_ms = 999
        self.assertNotEqual(b.gimbal.delay_ms, 999)

    def test_cli_overrides(self):
        args = build_parser().parse_args(
            ["track", "clip.mp4", "--delay-ms", "50", "--slew-dps", "300", "--fps", "240"])
        base = default_config()
        cfg = apply_overrides(base, args)
        self.assertEqual(cfg.gimbal.delay_ms, 50)
        self.assertEqual(cfg.gimbal.max_slew_dps, 300)
        self.assertEqual(cfg.video.fps_override, 240)
        self.assertNotEqual(base.gimbal.delay_ms, 50)  # original untouched


if __name__ == "__main__":
    unittest.main()
