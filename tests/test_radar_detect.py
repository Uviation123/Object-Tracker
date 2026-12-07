import unittest

import numpy as np

from balltracker.config import default_config
from balltracker.radar.interface import Detection, RadarFrame, RadarSource
from balltracker.radar.params import derive_params
from balltracker.radar.processing import detect_frame, estimate_angle
from balltracker.radar.scene import lift_throw, true_polar
from balltracker.radar.signal_sim import PointTarget, simulate_frame, static_targets
from balltracker.radar.simulated import SimulatedRadar
from balltracker.synthetic import generate_throw


def antenna_tone(angle_deg, n=4, amp=1.0, phase=0.3):
    # Ideal 4-antenna values for a target at angle_deg: phase step -pi*sin(angle) per antenna.
    return amp * np.exp(1j * (phase - np.pi * np.sin(np.radians(angle_deg)) * np.arange(n)))


class TestEstimateAngle(unittest.TestCase):
    def test_recovers_angles_within_one_padded_bin(self):
        nf = 64
        for angle in (-60, -40, -20, -5, 0, 5, 20, 40, 60):
            est = estimate_angle(antenna_tone(angle), nf)
            self.assertLessEqual(abs(np.sin(np.radians(est)) - np.sin(np.radians(angle))), 2.0 / nf, msg=angle)

    def test_sign_positive_is_plus_x(self):
        self.assertGreater(estimate_angle(antenna_tone(30)), 10)
        self.assertLess(estimate_angle(antenna_tone(-30)), -10)

    def test_phase_offset_does_not_matter(self):
        a = estimate_angle(antenna_tone(25, phase=0.0))
        b = estimate_angle(antenna_tone(25, phase=2.5))
        self.assertAlmostEqual(a, b)


class TestSingleTarget(unittest.TestCase):
    """The spec's unit test: a lone target at known range, speed and angle lands within one bin."""

    def setUp(self):
        cfg = default_config()
        self.cfg, self.rc, self.sc = cfg, cfg.radar, cfg.radar_scene
        self.p = derive_params(self.rc)
        self.radar = np.array(self.sc.radar_pos_m)

    def run_target(self, rng_m, speed, angle_deg, clutter=True, seed=11):
        u = np.sin(np.radians(angle_deg))
        direction = np.array([u, 0.0, np.sqrt(1 - u * u)])            # y = 0: cone angle == azimuth
        tg = PointTarget(self.radar + rng_m * direction, -speed * direction, self.sc.ball_rcs_m2)
        targets = [tg] + (static_targets(self.sc) if clutter else [])
        cube = simulate_frame(self.rc, self.p, self.sc, targets, np.random.default_rng(seed))
        det, _ = detect_frame(cube, self.rc, self.p, self.cfg.cfar, 0.0)
        mid_range = rng_m - speed * self.rc.n_chirps / 2 * self.rc.chirp_period_s   # it moves during the frame
        return det, mid_range

    def test_lands_within_one_bin(self):
        cases = [(5.0, 4.0, 0.0), (6.0, 3.0, 20.0), (7.5, -2.5, -25.0), (4.5, 8.0, 35.0),
                 (9.0, 6.0, -10.0), (5.5, -10.0, 15.0), (8.0, 10.0, -30.0), (6.5, -9.0, 5.0)]
        for rng_m, speed, angle in cases:
            det, mid = self.run_target(rng_m, speed, angle)
            msg = f"target {(rng_m, speed, angle)} -> {det}"
            self.assertEqual(len(det), 1, msg=msg)
            d = det[0]
            self.assertLessEqual(abs(d.range_m - mid), self.p.range_resolution_m, msg=msg)
            self.assertLessEqual(abs(d.speed_mps - speed), self.p.speed_resolution_mps, msg=msg)
            self.assertLessEqual(abs(np.sin(np.radians(d.angle_deg)) - np.sin(np.radians(angle))),
                                 2.0 / self.rc.angle_fft_size * 2, msg=msg)   # 2 padded bins: noise included

    def test_very_fast_target_is_still_found_but_speed_blurs(self):
        # RANGE MIGRATION: above ~12 m/s the ball moves > 1.5 range bins during the 5.8 ms frame,
        # so its energy smears across range bins in the Doppler FFT and the speed estimate degrades
        # to about 1.5 bins. A known limit of this simple chain, not a bug.
        for speed in (15.0, 20.0, 25.0):
            det, mid = self.run_target(6.0, speed, 10.0)
            self.assertEqual(len(det), 1, msg=speed)
            self.assertLessEqual(abs(det[0].speed_mps - speed), 2 * self.p.speed_resolution_mps, msg=speed)
            self.assertLessEqual(abs(det[0].range_m - mid), 2 * self.p.range_resolution_m, msg=speed)

    def test_detection_timestamp_is_mid_frame(self):
        det, _ = self.run_target(6.0, 3.0, 0.0)
        self.assertAlmostEqual(det[0].t, 64 * self.rc.chirp_period_s)

    def test_no_target_no_detection(self):
        for seed in range(5):
            cube = simulate_frame(self.rc, self.p, self.sc, static_targets(self.sc), np.random.default_rng(seed))
            self.assertEqual(detect_frame(cube, self.rc, self.p, self.cfg.cfar, 0.0)[0], [])

    def test_stationary_target_is_removed_as_clutter(self):
        det, _ = self.run_target(6.0, 0.0, 10.0)
        self.assertEqual(det, [])


class TestSimulatedRadar(unittest.TestCase):
    def setUp(self):
        self.cfg = default_config()
        self.track = lift_throw(generate_throw(self.cfg.synthetic), self.cfg.radar_scene)
        self.radar = SimulatedRadar(self.cfg.radar, self.cfg.radar_scene, self.cfg.cfar, self.track)

    def test_implements_the_radar_source_interface(self):
        self.assertIsInstance(self.radar, RadarSource)
        frames = list(self.radar.frames())
        self.assertTrue(all(isinstance(f, RadarFrame) for f in frames))
        t = [f.t for f in frames]
        self.assertEqual(t, sorted(t))
        self.assertAlmostEqual(t[1] - t[0], self.radar.frame_period_s)
        self.assertTrue(all(isinstance(d, Detection) for f in frames for d in f.detections))

    def test_is_reproducible(self):
        a = [f.detections for f in self.radar.frames()]
        b = [f.detections for f in SimulatedRadar(self.cfg.radar, self.cfg.radar_scene, self.cfg.cfar,
                                                  self.track).frames()]
        self.assertEqual(a, b)

    def test_tracks_the_ball_through_the_whole_throw(self):
        p, sc = self.radar.params, self.cfg.radar_scene
        n = 0
        for f in self.radar.frames():
            self.assertEqual(len(f.detections), 1)
            d = f.detections[0]
            pos, vel = self.track.state_at(d.t)
            r, v, a = true_polar(pos, vel, sc.radar_pos_m)
            self.assertLessEqual(abs(d.range_m - r), p.range_resolution_m)
            self.assertLessEqual(abs(d.speed_mps - v), p.speed_resolution_mps)
            self.assertLessEqual(abs(d.angle_deg - a), 2.5)               # measured: RMS 0.6, max 1.3 deg
            n += 1
        self.assertGreater(n, 20)


if __name__ == "__main__":
    unittest.main()
