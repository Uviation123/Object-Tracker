import unittest
from dataclasses import replace

import numpy as np

from balltracker.config import default_config
from balltracker.radar.params import derive_params
from balltracker.radar.processing import range_fft
from balltracker.radar.signal_sim import PointTarget, simulate_frame


def tones(n_samples, bins_and_amps, shape=(1, 1)):
    # Complex tones whose frequency is `bin` FFT-bins (can be fractional), the same on every chirp.
    n = np.arange(n_samples)
    x = sum(a * np.exp(2j * np.pi * k * n / n_samples) for k, a in bins_and_amps)
    return np.broadcast_to(x, (*shape, n_samples)).copy()


class TestRangeFFT(unittest.TestCase):
    def test_shape_dtype_and_input_untouched(self):
        cube = tones(256, [(40, 1.0)], shape=(4, 8))
        before = cube.copy()
        out = range_fft(cube)
        self.assertEqual(out.shape, cube.shape)
        self.assertTrue(np.iscomplexobj(out))
        np.testing.assert_array_equal(cube, before)

    def test_rectangular_matches_plain_fft(self):
        cube = tones(256, [(40, 1.0), (90.3, 0.5)], shape=(2, 3))
        np.testing.assert_allclose(range_fft(cube, window=False), np.fft.fft(cube, axis=-1), atol=1e-9)

    def test_tone_on_a_bin_lands_in_that_bin(self):
        for window in (False, True):
            spec = np.abs(range_fft(tones(256, [(73, 1.0)]), window=window)[0, 0])
            self.assertEqual(int(np.argmax(spec)), 73)

    def test_fft_runs_along_samples_not_chirps(self):
        # Different tone on each chirp: each chirp's own peak must show up on its own row.
        cube = np.stack([tones(256, [(20 + 10 * m, 1.0)])[0, 0] for m in range(4)])[None]
        peaks = np.argmax(np.abs(range_fft(cube, window=False)[0]), axis=-1)
        np.testing.assert_array_equal(peaks, [20, 30, 40, 50])

    def test_window_scales_peak_by_about_half(self):
        # Hann window averages 0.5, so a bin-centred tone of amplitude 1 peaks at ~0.5 * N.
        rect = np.abs(range_fft(tones(256, [(73, 1.0)]), window=False)[0, 0]).max()
        hann = np.abs(range_fft(tones(256, [(73, 1.0)]), window=True)[0, 0]).max()
        self.assertAlmostEqual(hann / rect, 0.5, places=2)

    def test_window_exposes_a_weak_tone_next_to_a_strong_one(self):
        # Strong tone between bins (worst leakage) + one 50 dB weaker, 40 bins away.
        cube = tones(256, [(100.5, 1.0), (140, 0.003)])
        expected = 0.003 * 0.5 * 256                       # weak tone's height with a Hann window
        hann = np.abs(range_fft(cube, window=True)[0, 0])[140]
        rect = np.abs(range_fft(cube, window=False)[0, 0])[140]
        self.assertAlmostEqual(hann, expected, delta=0.2 * expected)    # window: weak tone intact
        self.assertGreater(rect, 2 * expected)                          # rectangular: leakage swamps it

    def test_simulated_target_peaks_at_its_range(self):
        cfg = default_config()
        p = derive_params(cfg.radar)
        scene = replace(cfg.radar_scene, clutter=())
        radar = np.array(scene.radar_pos_m)
        tg = PointTarget(radar + [0.0, 0.0, 6.0], np.zeros(3), scene.ball_rcs_m2)
        with_t = simulate_frame(cfg.radar, p, scene, [tg], np.random.default_rng(1))
        noise = simulate_frame(cfg.radar, p, scene, [], np.random.default_rng(1))
        profile = np.abs(range_fft(with_t - noise)[0]).mean(axis=0)     # average over chirps
        self.assertLessEqual(abs(int(np.argmax(profile)) * p.range_resolution_m - 6.0), p.range_resolution_m)


if __name__ == "__main__":
    unittest.main()
