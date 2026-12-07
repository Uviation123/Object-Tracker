import unittest

import numpy as np

from balltracker.config import default_config
from balltracker.radar.params import derive_params
from balltracker.radar.processing import doppler_fft, range_fft, remove_static_clutter, speed_axis
from balltracker.radar.signal_sim import PointTarget, simulate_frame, static_targets


class TestClutterRemoval(unittest.TestCase):
    def setUp(self):
        cfg = default_config()
        self.rc, self.sc = cfg.radar, cfg.radar_scene
        self.p = derive_params(self.rc)
        self.radar = np.array(self.sc.radar_pos_m)

    def pure(self, targets, scene=None, seed=1):
        scene = scene or self.sc
        a = simulate_frame(self.rc, self.p, scene, targets, np.random.default_rng(seed))
        return a - simulate_frame(self.rc, self.p, scene, [], np.random.default_rng(seed))

    def ball(self, v, z=6.0):
        return PointTarget(self.radar + [0, 0, z], np.array([0, 0, -v]), self.sc.ball_rcs_m2)

    def test_shape_and_input_untouched(self):
        prof = range_fft(self.pure([self.ball(5.0)]))
        before = prof.copy()
        out = remove_static_clutter(prof)
        self.assertEqual(out.shape, prof.shape)
        np.testing.assert_array_equal(prof, before)

    def test_static_reflectors_vanish(self):
        prof = range_fft(self.pure(static_targets(self.sc)))
        self.assertGreater(np.abs(prof).max(), 100.0)
        self.assertLess(np.abs(remove_static_clutter(prof)).max(), 1e-6 * np.abs(prof).max())

    def test_moving_ball_survives(self):
        prof = range_fft(self.pure([self.ball(5.0)]))
        kept = np.abs(remove_static_clutter(prof)).max() / np.abs(prof).max()
        self.assertGreater(kept, 0.99)

    def test_zero_speed_ball_is_removed(self):
        # The known cost of the method: no speed toward the radar -> looks like clutter.
        prof = range_fft(self.pure([self.ball(0.0)]))
        self.assertLess(np.abs(remove_static_clutter(prof)).max(), 1e-6 * np.abs(prof).max())

    def test_ball_stands_out_of_wall_and_noise(self):
        # Full scene: ball + ground + wall + noise. Before removal the strongest cell is clutter
        # at 0 m/s; after, it is the ball.
        v = 5.0
        cube = simulate_frame(self.rc, self.p, self.sc, [self.ball(v), *static_targets(self.sc)],
                              np.random.default_rng(3))
        profiles = range_fft(cube)
        speeds = speed_axis(self.rc.n_chirps, self.p.speed_resolution_mps)
        before = np.abs(doppler_fft(profiles)[0])
        i0, _ = np.unravel_index(np.argmax(before), before.shape)
        self.assertAlmostEqual(speeds[i0], 0.0)
        after = np.abs(doppler_fft(remove_static_clutter(profiles))[0])
        i, r = np.unravel_index(np.argmax(after), after.shape)
        mid_range = 6.0 - v * self.rc.n_chirps / 2 * self.rc.chirp_period_s
        self.assertLessEqual(abs(r * self.p.range_resolution_m - mid_range), self.p.range_resolution_m)
        self.assertLessEqual(abs(speeds[i] - v), self.p.speed_resolution_mps)


if __name__ == "__main__":
    unittest.main()
