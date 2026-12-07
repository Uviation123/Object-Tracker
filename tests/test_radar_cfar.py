import unittest
from dataclasses import replace

import numpy as np

from balltracker.config import CFARConfig, default_config
from balltracker.radar.params import derive_params
from balltracker.radar.processing import (cfar_alpha, cfar_detect, cfar_mask, doppler_fft, range_doppler_power,
                                          range_fft, remove_static_clutter, speed_axis, _window_sums)
from balltracker.radar.scene import lift_throw, radar_frame_times, true_polar
from balltracker.radar.signal_sim import ball_target, simulate_frame, static_targets
from balltracker.synthetic import generate_throw

CFG = CFARConfig()
HALF_R = CFG.guard_range + CFG.train_range          # 10: edge cells that cannot be tested


def noise_map(seed=0, shape=(128, 256), mean=1.0):
    return np.random.default_rng(seed).exponential(mean, shape)     # power of complex Gaussian noise


class TestHelpers(unittest.TestCase):
    def test_alpha_gives_back_the_pfa(self):
        for n, pfa in ((332, 1e-6), (50, 1e-3)):
            alpha = cfar_alpha(n, pfa)
            self.assertAlmostEqual((1 + alpha / n) ** (-n), pfa, delta=pfa * 1e-6)

    def test_window_sums_match_brute_force_and_wrap_in_doppler(self):
        p = np.random.default_rng(1).random((10, 20))
        out = _window_sums(p, 2, 3)
        self.assertEqual(out.shape, (10, 20 - 6))
        for d, c in ((0, 0), (9, 5), (4, 13)):
            rows = np.arange(d - 2, d + 3) % 10                         # Doppler wraps
            self.assertAlmostEqual(out[d, c], p[np.ix_(rows, np.arange(c, c + 7))].sum())

    def test_power_sums_antennas(self):
        rd = np.zeros((4, 3, 5), complex)
        rd[:, 1, 2] = [1, 2j, -3, 0]
        self.assertAlmostEqual(range_doppler_power(rd)[1, 2], 1 + 4 + 9)


class TestCFAR(unittest.TestCase):
    def test_false_alarm_rate_is_about_pfa(self):
        cfg = replace(CFG, pfa=1e-3)
        hits, _ = cfar_mask(noise_map(5), cfg)
        tested = 128 * (256 - 2 * HALF_R)
        expected = 1e-3 * tested                                        # ~30
        self.assertGreater(hits.sum(), 0.4 * expected)
        self.assertLess(hits.sum(), 2.5 * expected)

    def test_threshold_follows_the_noise_level(self):
        # Scaling the whole map (louder noise, more gain...) changes nothing: that is "constant" FAR.
        p = noise_map(2)
        p[60, 100] = 5000.0
        a, b = cfar_mask(p, CFG)[0], cfar_mask(100.0 * p, CFG)[0]
        np.testing.assert_array_equal(a, b)
        self.assertTrue(a[60, 100])

    def test_untested_edge_cells_never_hit(self):
        p = noise_map(3)
        p[10, 4] = 1e6                                                  # inside the range-edge margin
        hits, thr = cfar_mask(p, CFG)
        self.assertFalse(hits[:, :HALF_R].any())
        self.assertTrue(np.isnan(thr[:, :HALF_R]).all())

    def test_single_target_gives_one_detection_at_its_cell(self):
        p = noise_map(4)
        p[70, 120] = 3000.0
        np.testing.assert_array_equal(cfar_detect(p, CFG), [[70, 120]])

    def test_target_below_threshold_is_not_detected(self):
        p = noise_map(4)
        p[70, 120] = 4.0                                                # a few dB over noise only
        self.assertEqual(len(cfar_detect(p, CFG)), 0)

    def test_wide_target_skirt_is_not_mistaken_for_noise(self):
        # Neighbours at half power sit inside the guard cells, so they must not raise the threshold.
        p = noise_map(6)
        p[69:72, 119:122] = 1500.0
        p[70, 120] = 3000.0
        np.testing.assert_array_equal(cfar_detect(p, CFG), [[70, 120]])

    def test_doppler_axis_wraps(self):
        p = noise_map(7)
        p[0, 120] = 3000.0
        p[127, 120] = 1500.0                                            # its skirt sits on the far edge
        np.testing.assert_array_equal(cfar_detect(p, CFG), [[0, 120]])

    def test_two_far_apart_targets_are_two_detections_strongest_first(self):
        p = noise_map(8)
        p[30, 60] = 2000.0
        p[100, 200] = 5000.0
        np.testing.assert_array_equal(cfar_detect(p, CFG), [[100, 200], [30, 60]])

    def test_pure_noise_gives_no_detections_at_default_pfa(self):
        for seed in range(5):
            self.assertEqual(len(cfar_detect(noise_map(seed), CFG)), 0)


class TestWholeChain(unittest.TestCase):
    def test_detects_the_ball_through_the_throw(self):
        cfg = default_config()
        rc, sc, p = cfg.radar, cfg.radar_scene, derive_params(cfg.radar)
        track = lift_throw(generate_throw(cfg.synthetic), sc)
        speeds = speed_axis(rc.n_chirps, p.speed_resolution_mps)
        found = good = false_alarms = 0
        times = radar_frame_times(track, rc.frame_rate_hz)
        for k, t in enumerate(times):
            ball = ball_target(track, float(t), sc)
            cube = simulate_frame(rc, p, sc, [ball, *static_targets(sc)], np.random.default_rng(sc.seed + k))
            power = range_doppler_power(doppler_fft(remove_static_clutter(range_fft(cube))))
            det = cfar_detect(power, cfg.cfar)
            r, v, _ = true_polar(ball.pos, ball.vel, sc.radar_pos_m)
            mid_range = r - v * rc.n_chirps / 2 * rc.chirp_period_s
            for d, rb in det:
                near = (abs(rb * p.range_resolution_m - mid_range) <= 2 * p.range_resolution_m
                        and abs(speeds[d] - v) <= 2 * p.speed_resolution_mps)
                good += near
                false_alarms += not near
            found += len(det) > 0
        self.assertGreaterEqual(found, len(times) - 1)                  # ball seen in (nearly) every frame
        self.assertEqual(good, found)
        self.assertEqual(false_alarms, 0)


if __name__ == "__main__":
    unittest.main()
