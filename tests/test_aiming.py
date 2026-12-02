"""Tests for the aiming modes: chase vs predict."""

import unittest
from dataclasses import replace

import numpy as np

from balltracker.aiming import MODES, DualAimer, lookahead_s, target_position
from balltracker.config import AimingConfig, GimbalConfig, default_config
from balltracker.gimbal import CameraModel, angle_distance_deg
from balltracker.kalman import KalmanFilter
from balltracker.synthetic import generate_throw


def run_aimers(cfg=None):
    # Run both aiming modes over one synthetic throw.
    #
    # Parameters:
    #     cfg: a Config; None = defaults.
    # Input: an optional config.
    # Output: (errors, camera, throw) where errors maps each mode to an array
    #         of angular errors in degrees (gimbal vs TRUE ball direction),
    #         skipping the first 30 frames while the filter warms up.
    cfg = cfg or default_config()
    th = generate_throw(cfg.synthetic)
    cam = CameraModel.from_config(cfg.gimbal, *th.frame_size_px)
    aimer = DualAimer(cfg.kalman, cfg.gimbal, cfg.aiming, cam, th.scale)
    ball = [cam.pixel_to_angles(*p) for p in th.scale.to_pixels(th.true_pos)]
    errs = {m: [] for m in MODES}
    for i, t, z in th.measurements():
        out = aimer.step(t, th.dt, z)
        if out is not None and i >= 30:
            for m in MODES:
                errs[m].append(angle_distance_deg(ball[i], out[m]))
    return {m: np.array(e) for m, e in errs.items()}, cam, th


class TestLookahead(unittest.TestCase):
    def test_auto_lead_equals_delay_when_inside_clamp(self):
        g = replace(GimbalConfig(), delay_ms=150.0)
        self.assertAlmostEqual(lookahead_s(g, AimingConfig()), 0.150)

    def test_auto_lead_is_clamped(self):
        a = AimingConfig()
        self.assertAlmostEqual(lookahead_s(replace(GimbalConfig(), delay_ms=10.0), a), a.min_lookahead_ms / 1000)
        self.assertAlmostEqual(lookahead_s(replace(GimbalConfig(), delay_ms=900.0), a), a.max_lookahead_ms / 1000)

    def test_explicit_lead_wins_even_outside_clamp(self):
        a = replace(AimingConfig(), lookahead_ms=40.0)
        self.assertAlmostEqual(lookahead_s(GimbalConfig(), a), 0.040)


class TestTargets(unittest.TestCase):
    def setUp(self):
        self.kf = KalmanFilter(default_config().kalman)
        self.kf.x = np.array([1.0, 2.0, 3.0, 0.0, 0.0, -9.81])      # moving right and falling
        self.kf.active = True

    def test_chase_is_the_current_position(self):
        np.testing.assert_allclose(target_position("chase", self.kf, 0.1), [1.0, 2.0])

    def test_predict_is_ahead_along_the_motion(self):
        x, y = target_position("predict", self.kf, 0.1)
        self.assertAlmostEqual(x, 1.0 + 3.0 * 0.1)
        self.assertAlmostEqual(y, 2.0 - 0.5 * 9.81 * 0.01)

    def test_predict_with_zero_lead_equals_chase(self):
        np.testing.assert_allclose(target_position("predict", self.kf, 0.0),
                                   target_position("chase", self.kf, 0.0))

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            target_position("sniff", self.kf, 0.1)


class TestDualAimer(unittest.TestCase):
    def test_no_output_before_first_detection_then_both_modes(self):
        cfg = default_config()
        cam = CameraModel.from_config(cfg.gimbal, 1280, 720)
        th = generate_throw()
        a = DualAimer(cfg.kalman, cfg.gimbal, cfg.aiming, cam, th.scale)
        self.assertIsNone(a.step(0.0, th.dt, None))
        out = a.step(th.dt, th.dt, th.true_pos[0])
        self.assertEqual(set(out), set(MODES))

    def test_predict_beats_chase_by_a_wide_margin(self):
        errs, _, _ = run_aimers()
        self.assertLess(errs["predict"].mean(), 0.5 * errs["chase"].mean())
        self.assertLess(errs["predict"].max(), errs["chase"].max())

    def test_predict_wins_on_several_seeds(self):
        for seed in (1, 2, 3):
            cfg = default_config()
            cfg = replace(cfg, synthetic=replace(cfg.synthetic, seed=seed))
            errs, _, _ = run_aimers(cfg)
            self.assertLess(errs["predict"].mean(), errs["chase"].mean(), f"seed {seed}")

    def test_predict_with_zero_lead_matches_chase(self):
        cfg = default_config()
        cfg = replace(cfg, aiming=replace(cfg.aiming, lookahead_ms=0.0))
        errs, _, _ = run_aimers(cfg)
        np.testing.assert_allclose(errs["predict"], errs["chase"])

    def test_best_lead_is_close_to_the_gimbal_delay(self):
        # Mean predict error vs lead: the minimum should sit near the 100 ms delay.
        means = {}
        for lead in (50, 100, 150):
            cfg = default_config()
            cfg = replace(cfg, aiming=replace(cfg.aiming, lookahead_ms=float(lead)))
            means[lead] = run_aimers(cfg)[0]["predict"].mean()
        self.assertLess(means[100], means[50])
        self.assertLess(means[100], means[150])
        self.assertLess(means[100], 1.0)          # under 1 degree at the right lead

    def test_chase_lag_scales_with_delay(self):
        lag = {}
        for delay in (50.0, 100.0):
            cfg = default_config()
            cfg = replace(cfg, gimbal=replace(cfg.gimbal, delay_ms=delay))
            lag[delay] = run_aimers(cfg)[0]["chase"].mean()
        self.assertGreater(lag[100.0], 1.7 * lag[50.0])


if __name__ == "__main__":
    unittest.main()
