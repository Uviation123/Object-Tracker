"""Tests for the fake-throw generator and pixel<->metre conversion.

If the generator is wrong, every later test built on it is meaningless,
so it gets checked against hand-derivable physics first."""

import unittest
from dataclasses import replace
from itertools import islice

import numpy as np

from balltracker.calibration import PixelScale
from balltracker.config import SyntheticConfig
from balltracker.synthetic import generate_throw, render_frames


def no_drag(**overrides) -> SyntheticConfig:
    # Default SyntheticConfig with air drag turned off.
    #
    # Parameters:
    #     **overrides: any other SyntheticConfig fields to change, e.g. fps=120.0.
    # Input: optional field overrides as keyword arguments.
    # Output: a SyntheticConfig with drag_per_m = 0 plus the overrides.
    return replace(SyntheticConfig(), drag_per_m=0.0, **overrides)


class TestPixelScale(unittest.TestCase):
    def test_round_trip_and_y_flip(self):
        s = PixelScale(px_per_m=200, image_height_px=720)
        np.testing.assert_allclose(s.to_world([0, 720]), [0, 0])         # bottom-left
        np.testing.assert_allclose(s.to_world([200, 520]), [1, 1])       # 1 m right, 1 m up
        pts = np.array([[1.5, 0.2], [3.0, 2.5]])
        np.testing.assert_allclose(s.to_world(s.to_pixels(pts)), pts)


class TestPhysics(unittest.TestCase):
    def test_timing_uses_fps(self):
        for fps in (120.0, 240.0):
            th = generate_throw(no_drag(fps=fps))
            self.assertAlmostEqual(th.dt, 1 / fps)
            np.testing.assert_allclose(np.diff(th.t), 1 / fps)

    def test_matches_textbook_parabola_without_drag(self):
        cfg = no_drag()
        th = generate_throw(cfg)
        a = np.radians(cfg.launch_angle_deg)
        v0 = cfg.launch_speed_mps * np.array([np.cos(a), np.sin(a)])
        expected = (np.array(cfg.start_pos_m) + np.outer(th.t, v0)
                    + 0.5 * np.outer(th.t ** 2, [0, -cfg.gravity_mps2]))
        np.testing.assert_allclose(th.true_pos, expected, atol=1e-9)
        np.testing.assert_allclose(th.true_acc, [[0, -cfg.gravity_mps2]] * th.n_frames)

    def test_drag_slows_the_ball(self):
        th = generate_throw(replace(SyntheticConfig(), drag_per_m=0.05))
        vx = th.true_vel[:, 0]
        self.assertTrue(np.all(np.diff(vx) < 0), "horizontal speed must keep dropping")
        self.assertLess(th.true_pos[-1, 0], generate_throw(no_drag()).true_pos[-1, 0])

    def test_stops_at_ground(self):
        cfg = SyntheticConfig(duration_s=5.0)          # longer than the flight
        th = generate_throw(cfg)
        self.assertTrue(np.all(th.true_pos[:, 1] >= cfg.ball_radius_m))
        self.assertLess(th.n_frames, 5.0 * cfg.fps)


class TestDetectorSimulation(unittest.TestCase):
    def test_same_seed_same_throw(self):
        a, b = generate_throw(), generate_throw()
        np.testing.assert_array_equal(a.meas, b.meas)
        c = generate_throw(replace(SyntheticConfig(), seed=7))
        self.assertFalse(np.array_equal(np.nan_to_num(a.meas), np.nan_to_num(c.meas)))

    def test_noise_level_matches_config(self):
        cfg = replace(SyntheticConfig(), noise_sigma_m=0.01, duration_s=3, start_pos_m=(0.3, 2.0))
        th = generate_throw(cfg)
        err = (th.meas - th.true_pos)[th.detected]
        self.assertAlmostEqual(err.std(), 0.01, delta=0.0015)
        self.assertAlmostEqual(err.mean(), 0.0, delta=0.002)   # unbiased

    def test_missed_frames_are_nan_and_consistent(self):
        th = generate_throw()
        self.assertTrue(np.all(np.isnan(th.meas[~th.detected])))
        self.assertFalse(np.any(np.isnan(th.meas[th.detected])))
        self.assertFalse(np.any(th.detected & ~th.in_frame))  # can't see off-screen
        streamed = list(th.measurements())
        self.assertEqual(len(streamed), th.n_frames)
        for i, _, z in streamed:
            self.assertEqual(z is None, not th.detected[i])

    def test_bursts_create_long_gaps(self):
        cfg = replace(SyntheticConfig(), dropout_rate=0.0, n_dropout_bursts=2, burst_length=10)
        th = generate_throw(cfg)
        missed_in_frame = ~th.detected & th.in_frame
        # Longest run of consecutive misses must be at least one burst long.
        longest = run = 0
        for m in missed_in_frame:
            run = run + 1 if m else 0
            longest = max(longest, run)
        self.assertGreaterEqual(longest, 10)

    def test_perfect_detector_option(self):
        cfg = replace(SyntheticConfig(), dropout_rate=0, n_dropout_bursts=0, noise_sigma_m=0)
        th = generate_throw(cfg)
        np.testing.assert_allclose(th.meas[th.detected], th.true_pos[th.detected])
        np.testing.assert_array_equal(th.detected, th.in_frame)


class TestRendering(unittest.TestCase):
    def test_ball_drawn_only_when_detected(self):
        cfg = SyntheticConfig()
        th = generate_throw(cfg)
        hit_i = int(np.flatnonzero(th.detected)[0])
        miss_i = int(np.flatnonzero(~th.detected & th.in_frame)[0])
        # Rendering is slow-ish, so only render up to the frames we need.
        frames = list(islice(render_frames(th, cfg), max(hit_i, miss_i) + 1))
        orange = np.array(cfg.ball_color_bgr, dtype=float)

        def color_dist_at_ball(i):
            # Distance between the ball color and the pixel at the true ball centre.
            #
            # Parameters:
            #     i: frame index.
            # Input: a frame number.
            # Output: color distance as a float (small = ball visible).
            u, v = th.scale.to_pixels(th.true_pos[i]).round().astype(int)
            return np.linalg.norm(frames[i][v, u].astype(float) - orange)

        w, h = cfg.frame_size_px
        self.assertEqual(frames[0].shape, (h, w, 3))
        self.assertLess(color_dist_at_ball(hit_i), 30, "ball centre should be ball-colored")
        self.assertGreater(color_dist_at_ball(miss_i), 100, "occluded frame must not show the ball")


if __name__ == "__main__":
    unittest.main()
