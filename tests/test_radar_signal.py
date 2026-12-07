import unittest
from dataclasses import replace

import numpy as np

from balltracker.config import default_config
from balltracker.radar.params import derive_params
from balltracker.radar.scene import lift_throw, radar_frame_times, true_polar
from balltracker.radar.signal_sim import PointTarget, ball_target, simulate_frame, static_targets
from balltracker.synthetic import generate_throw


class TestRadarSignal(unittest.TestCase):
    def setUp(self):
        cfg = default_config()
        self.rc, self.sc = cfg.radar, cfg.radar_scene
        self.p = derive_params(self.rc)
        self.quiet = replace(self.sc, clutter=())                      # no clutter
        self.radar = np.array(self.sc.radar_pos_m)

    def frame(self, tg, scene=None, seed=0):
        # Pure signal: the echo is defined relative to the noise level, so we cannot just switch
        # the noise off. Instead subtract a noise-only frame made with the same seed.
        scene = scene or self.quiet
        with_target = simulate_frame(self.rc, self.p, scene, [tg], np.random.default_rng(seed))
        noise_only = simulate_frame(self.rc, self.p, scene, [], np.random.default_rng(seed))
        return with_target - noise_only

    def test_cube_shape(self):
        cube = self.frame(PointTarget(self.radar + [0, 0, 6.0], np.zeros(3), 3.4e-3))
        self.assertEqual(cube.shape, (self.rc.n_rx, self.rc.n_chirps, self.rc.n_samples))
        self.assertTrue(np.iscomplexobj(cube))

    def test_beat_tone_sits_at_the_range_bin(self):
        # Range check without the project's own range FFT: find the tone's frequency with numpy.
        rng_m = 6.0
        cube = self.frame(PointTarget(self.radar + [0, 0, rng_m], np.zeros(3), 3.4e-3))
        spectrum = np.abs(np.fft.fft(cube[0, 0]))
        expected = rng_m / self.p.range_resolution_m
        self.assertLess(abs(int(np.argmax(spectrum)) - expected), 1.0)

    def test_phase_step_per_chirp_is_doppler(self):
        v = 5.0                                                         # m/s toward the radar
        tg = PointTarget(self.radar + [0, 0, 6.0], np.array([0, 0, -v]), 3.4e-3)
        cube = self.frame(tg)
        # First sample (t_n = 0): the beat tone's own drift (tiny range-Doppler coupling) has not built up yet.
        step = np.angle(cube[0, 1, 0] * np.conj(cube[0, 0, 0]))         # same sample, next chirp
        expected = -4 * np.pi * v * self.rc.chirp_period_s / self.p.wavelength_m
        self.assertAlmostEqual(step, expected, places=2)

    def test_echo_amplitude_falls_as_one_over_range_squared(self):
        a5 = np.abs(self.frame(PointTarget(self.radar + [0, 0, 5.0], np.zeros(3), 3.4e-3))).mean()
        a10 = np.abs(self.frame(PointTarget(self.radar + [0, 0, 10.0], np.zeros(3), 3.4e-3))).mean()
        self.assertAlmostEqual(a5 / a10, 4.0, delta=0.05)

    def test_antenna_phase_step_encodes_angle(self):
        pos = self.radar + 8.0 * np.array([np.sin(np.radians(20)), 0.0, np.cos(np.radians(20))])
        cube = self.frame(PointTarget(pos, np.zeros(3), 3.4e-3))
        step = np.angle(cube[1, 0, 10] * np.conj(cube[0, 0, 10]))
        u = true_polar(pos, np.zeros(3), self.radar)[2]
        self.assertAlmostEqual(step, -np.pi * np.sin(np.radians(u)), places=2)

    def test_noise_power_and_reproducibility(self):
        scene = replace(self.sc, clutter=())
        a = simulate_frame(self.rc, self.p, scene, [], np.random.default_rng(3))
        b = simulate_frame(self.rc, self.p, scene, [], np.random.default_rng(3))
        np.testing.assert_array_equal(a, b)
        self.assertAlmostEqual(float(np.mean(np.abs(a) ** 2)), 1.0, delta=0.02)

    def test_lifted_throw_has_radial_speed(self):
        cfg = default_config()
        track = lift_throw(generate_throw(cfg.synthetic), self.sc)
        t = radar_frame_times(track, self.rc.frame_rate_hz)
        self.assertGreater(len(t), 15)
        tg = ball_target(track, float(t[0]), self.sc)
        r, v, _ = true_polar(tg.pos, tg.vel, self.radar)
        self.assertLess(r, self.p.max_range_m)
        self.assertGreater(v, 1.0)
        self.assertIsNone(ball_target(track, track.duration + 1.0, self.sc))

    def test_clutter_is_the_same_every_chirp(self):
        scene = self.sc
        cube = (simulate_frame(self.rc, self.p, scene, static_targets(scene), np.random.default_rng(0))
                - simulate_frame(self.rc, self.p, scene, [], np.random.default_rng(0)))
        np.testing.assert_allclose(cube[:, 0], cube[:, 50], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
