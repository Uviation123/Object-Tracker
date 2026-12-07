import unittest
from dataclasses import replace

import numpy as np

from balltracker.config import default_config
from balltracker.radar.params import derive_params
from balltracker.radar.processing import doppler_fft, range_fft, speed_axis
from balltracker.radar.signal_sim import PointTarget, simulate_frame


def chirp_tones(n_chirps, n_range, cycles_by_range_bin, n_rx=1):
    # Cube whose range bin r holds a tone of `cycles_by_range_bin[r]` cycles over the chirps.
    m = np.arange(n_chirps)[:, None]
    cube = np.zeros((n_chirps, n_range), dtype=complex)
    for r, k in cycles_by_range_bin.items():
        cube[:, r] = np.exp(2j * np.pi * k * m[:, 0] / n_chirps)
    return np.broadcast_to(cube, (n_rx, n_chirps, n_range)).copy()


class TestSpeedAxis(unittest.TestCase):
    def test_layout_and_sign(self):
        v = speed_axis(128, 0.42)
        self.assertEqual(len(v), 128)
        self.assertAlmostEqual(v[64], 0.0)
        self.assertAlmostEqual(v[0], 64 * 0.42)             # index 0 = fastest APPROACHING
        self.assertAlmostEqual(v[1] - v[0], -0.42)


class TestDopplerFFT(unittest.TestCase):
    def test_shape_dtype_and_input_untouched(self):
        cube = chirp_tones(128, 16, {3: 5}, n_rx=2)
        before = cube.copy()
        out = doppler_fft(cube)
        self.assertEqual(out.shape, cube.shape)
        self.assertTrue(np.iscomplexobj(out))
        np.testing.assert_array_equal(cube, before)

    def test_rectangular_matches_shifted_fft(self):
        cube = chirp_tones(128, 16, {3: 5, 7: -12.4})
        expected = np.fft.fftshift(np.fft.fft(cube, axis=1), axes=1)
        np.testing.assert_allclose(doppler_fft(cube, window=False), expected, atol=1e-9)

    def test_zero_speed_lands_in_the_middle(self):
        for window in (False, True):
            spec = np.abs(doppler_fft(chirp_tones(128, 16, {4: 0}), window=window)[0, :, 4])
            self.assertEqual(int(np.argmax(spec)), 64)

    def test_tone_lands_on_its_shifted_bin(self):
        spec = np.abs(doppler_fft(chirp_tones(128, 16, {4: 9, 6: -20}), window=False)[0])
        self.assertEqual(int(np.argmax(spec[:, 4])), 64 + 9)
        self.assertEqual(int(np.argmax(spec[:, 6])), 64 - 20)

    def test_fft_runs_along_chirps_not_range(self):
        # Different tone per range bin: each column keeps its own peak.
        spec = np.abs(doppler_fft(chirp_tones(128, 4, {0: 1, 1: 2, 2: 3, 3: 4}), window=False)[0])
        np.testing.assert_array_equal(np.argmax(spec, axis=0), [65, 66, 67, 68])

    def test_window_scales_peak_by_about_half(self):
        rect = np.abs(doppler_fft(chirp_tones(128, 4, {2: 9}), window=False)[0]).max()
        hann = np.abs(doppler_fft(chirp_tones(128, 4, {2: 9}), window=True)[0]).max()
        self.assertAlmostEqual(hann / rect, 0.5, places=2)

    def test_simulated_ball_peaks_at_its_range_and_speed(self):
        cfg = default_config()
        p = derive_params(cfg.radar)
        scene = replace(cfg.radar_scene, clutter=())
        radar = np.array(scene.radar_pos_m)
        speeds = speed_axis(cfg.radar.n_chirps, p.speed_resolution_mps)
        for v in (5.0, -3.0, 12.0):                                   # approaching, receding, fast
            tg = PointTarget(radar + [0, 0, 6.0], np.array([0, 0, -v]), scene.ball_rcs_m2)
            sig = (simulate_frame(cfg.radar, p, scene, [tg], np.random.default_rng(1))
                   - simulate_frame(cfg.radar, p, scene, [], np.random.default_rng(1)))
            rd = np.abs(doppler_fft(range_fft(sig))[0])               # (speed, range)
            i, r = np.unravel_index(np.argmax(rd), rd.shape)
            # The ball keeps moving during the 5.8 ms frame (7 cm at 12 m/s, > 1 bin), so the
            # map shows its MID-frame range, not where it started.
            mid_frame_range = 6.0 - v * cfg.radar.n_chirps / 2 * cfg.radar.chirp_period_s
            self.assertLessEqual(abs(r * p.range_resolution_m - mid_frame_range), p.range_resolution_m)
            self.assertLessEqual(abs(speeds[i] - v), p.speed_resolution_mps, msg=f"v={v}")


if __name__ == "__main__":
    unittest.main()
