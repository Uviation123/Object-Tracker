"""Tests for the metrics, first with hand-made numbers whose answers are obvious,
then on the full synthetic pipeline."""

import unittest
from dataclasses import replace

import numpy as np

from balltracker.aiming import DualAimer
from balltracker.config import default_config
from balltracker.gimbal import CameraModel, angle_distance_deg
from balltracker.metrics import (FrameTimer, aim_stats, error_stats, horizon_frames,
                                 prediction_error_cm)
from balltracker.synthetic import generate_throw


class TestAimStats(unittest.TestCase):
    def test_hit_rate_counts_errors_within_radius(self):
        s = aim_stats(np.array([0.1, 0.4, 0.6, 2.0]), 0.5)
        self.assertEqual(s.n, 4)
        self.assertAlmostEqual(s.hit_rate, 0.5)              # 0.1 and 0.4 hit
        self.assertAlmostEqual(s.mean_deg, 0.775)
        self.assertAlmostEqual(s.worst_deg, 2.0)
        self.assertAlmostEqual(s.median_deg, 0.5)

    def test_boundary_counts_as_a_hit(self):
        self.assertEqual(aim_stats(np.array([0.5]), 0.5).hit_rate, 1.0)

    def test_per_frame_radius(self):
        s = aim_stats(np.array([1.0, 1.0]), np.array([0.5, 2.0]))
        self.assertAlmostEqual(s.hit_rate, 0.5)

    def test_unknown_frames_are_ignored_not_counted_as_misses(self):
        s = aim_stats(np.array([0.1, np.nan, np.nan, 0.2]), 0.5)
        self.assertEqual(s.n, 2)
        self.assertEqual(s.hit_rate, 1.0)

    def test_nothing_known_gives_nan(self):
        s = aim_stats(np.array([np.nan, np.nan]), 0.5)
        self.assertEqual(s.n, 0)
        self.assertTrue(np.isnan(s.hit_rate))


class TestPredictionError(unittest.TestCase):
    def test_horizon_frames(self):
        self.assertEqual(horizon_frames(0.15, 240), 36)
        self.assertEqual(horizon_frames(0.15, 30), 4)        # 4.5 rounds to 4 (banker's rounding)
        self.assertEqual(horizon_frames(0.001, 30), 1)        # never less than one frame

    def test_perfect_predictor_has_zero_error(self):
        truth = np.column_stack([np.arange(10) * 0.1, np.zeros(10)])
        pred = np.roll(truth, -3, axis=0)                     # pred[i] = truth[i + 3]
        err = prediction_error_cm(pred, truth, 3)
        np.testing.assert_allclose(err[:7], 0.0, atol=1e-12)
        self.assertTrue(np.all(np.isnan(err[7:])))            # no truth 3 frames past the end

    def test_hold_baseline_error_is_speed_times_horizon(self):
        # Ball moving 0.1 m per frame; "hold" predicts it stays put. After 3 frames
        # it has moved 0.3 m = 30 cm.
        truth = np.column_stack([np.arange(10) * 0.1, np.zeros(10)])
        err = prediction_error_cm(truth, truth, 3)
        np.testing.assert_allclose(err[:7], 30.0)

    def test_nan_in_prediction_or_truth_gives_nan(self):
        truth = np.zeros((6, 2))
        pred = np.zeros((6, 2))
        pred[1] = np.nan
        truth[4] = np.nan
        err = prediction_error_cm(pred, truth, 2)
        self.assertTrue(np.isnan(err[1]))     # prediction missing
        self.assertTrue(np.isnan(err[2]))     # truth at frame 4 missing
        self.assertEqual(err[0], 0.0)

    def test_shift_beyond_length_is_all_nan(self):
        err = prediction_error_cm(np.zeros((3, 2)), np.zeros((3, 2)), 5)
        self.assertTrue(np.all(np.isnan(err)))

    def test_error_stats(self):
        s = error_stats(np.array([1.0, 2.0, 3.0, np.nan, 4.0]))
        self.assertEqual(s.n, 4)
        self.assertAlmostEqual(s.mean, 2.5)
        self.assertAlmostEqual(s.median, 2.5)
        self.assertGreater(s.p95, 3.5)
        self.assertEqual(error_stats(np.array([np.nan])).n, 0)


class TestFrameTimer(unittest.TestCase):
    def test_fps_from_a_fake_clock(self):
        now = [0.0]
        timer = FrameTimer(clock=lambda: now[0])
        for _ in range(10):
            timer.start()
            now[0] += 0.005                # each frame takes 5 ms
            timer.stop()
            now[0] += 1.0                  # time spent outside the timed window is ignored
        self.assertAlmostEqual(timer.fps, 200.0)
        self.assertAlmostEqual(timer.mean_ms, 5.0)

    def test_nan_before_any_frame_and_stop_needs_start(self):
        timer = FrameTimer()
        self.assertTrue(np.isnan(timer.fps))
        with self.assertRaises(RuntimeError):
            timer.stop()


class TestOnSyntheticThrow(unittest.TestCase):
    def run_pipeline(self, cfg):
        # Run chase and predict on one synthetic throw and collect metric inputs.
        #
        # Parameters:
        #     cfg: a Config.
        # Input: a config.
        # Output: dict with err (per-mode angular error arrays), radius_deg, pred_kf and
        #         pred_hold ((N,2) predictions in metres) and truth ((N,2) true positions).
        th = generate_throw(cfg.synthetic)
        cam = CameraModel.from_config(cfg.gimbal, *th.frame_size_px)
        aimer = DualAimer(cfg.kalman, cfg.gimbal, cfg.aiming, cam, th.scale)
        h = cfg.metrics.prediction_horizon_ms / 1000
        ball = [cam.pixel_to_angles(*p) for p in th.scale.to_pixels(th.true_pos)]
        n = th.n_frames
        out = {"chase": np.full(n, np.nan), "predict": np.full(n, np.nan),
               "kf": np.full((n, 2), np.nan), "hold": np.full((n, 2), np.nan)}
        for i, t, z in th.measurements():
            angles = aimer.step(t, th.dt, z)
            if angles is not None:
                for m in ("chase", "predict"):
                    out[m][i] = angle_distance_deg(ball[i], angles[m])
                out["kf"][i] = aimer.kf.predict_ahead(h)
                out["hold"][i] = aimer.kf.position
        radius = cam.angular_radius_deg(th.scale.m_to_px(th.ball_radius_m))
        return th, out, radius, horizon_frames(h, th.fps)

    def test_predict_hits_far_more_often_than_chase(self):
        th, out, radius, _ = self.run_pipeline(default_config())
        warm = np.arange(th.n_frames) >= 40
        chase = aim_stats(np.where(warm, out["chase"], np.nan), radius)
        predict = aim_stats(np.where(warm, out["predict"], np.nan), radius)
        self.assertLess(chase.hit_rate, 0.1)
        self.assertGreater(predict.hit_rate, 0.6)

    def test_kalman_forecast_beats_holding_still(self):
        th, out, _, k = self.run_pipeline(default_config())
        warm = np.arange(th.n_frames) >= 40
        kf = error_stats(np.where(warm, prediction_error_cm(out["kf"], th.true_pos, k), np.nan))
        hold = error_stats(np.where(warm, prediction_error_cm(out["hold"], th.true_pos, k), np.nan))
        self.assertLess(kf.median, 0.25 * hold.median)
        self.assertLess(kf.median, 5.0)                       # a few cm at 150 ms ahead

    def test_longer_horizon_means_larger_error(self):
        errs = []
        for ms in (50.0, 150.0, 300.0):
            cfg = default_config()
            cfg = replace(cfg, metrics=replace(cfg.metrics, prediction_horizon_ms=ms))
            th, out, _, k = self.run_pipeline(cfg)
            warm = np.arange(th.n_frames) >= 40
            errs.append(error_stats(np.where(warm, prediction_error_cm(out["kf"], th.true_pos, k), np.nan)).median)
        self.assertLess(errs[0], errs[1])
        self.assertLess(errs[1], errs[2])


if __name__ == "__main__":
    unittest.main()
