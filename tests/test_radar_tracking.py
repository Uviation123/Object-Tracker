import unittest

import numpy as np

from balltracker.config import KalmanConfig, default_config
from balltracker.kalman import KalmanFilter
from balltracker.radar.interface import Detection, RadarFrame, RadarSource
from balltracker.radar.scene import lift_throw
from balltracker.radar.simulated import SimulatedRadar
from balltracker.radar.tracking import choose_detection, detection_sigma, detection_to_position, track_radar
from balltracker.synthetic import generate_throw

RADAR = (2.5, 1.2, 0.0)


def det(range_m, angle_deg, snr=20.0, t=0.0):
    return Detection(t=t, range_m=range_m, speed_mps=0.0, angle_deg=angle_deg, snr_db=snr)


class TestGeometry(unittest.TestCase):
    def test_straight_ahead(self):
        np.testing.assert_allclose(detection_to_position(det(6.0, 0.0), RADAR), [2.5, 6.0])

    def test_off_axis(self):
        np.testing.assert_allclose(detection_to_position(det(6.0, 30.0), RADAR),
                                   [2.5 + 3.0, np.sqrt(36 - 9)])

    def test_ball_at_radar_height_is_recovered_exactly(self):
        ball = np.array([4.0, 1.2, 7.0])
        d = ball - np.array(RADAR)
        r = np.linalg.norm(d)
        pos = detection_to_position(det(r, np.degrees(np.arcsin(d[0] / r))), RADAR)
        np.testing.assert_allclose(pos, [4.0, 7.0])

    def test_unseen_height_inflates_z_by_about_h_squared_over_2z(self):
        h, z = 1.0, 6.0
        d = np.array([0.0, h, z])
        pos = detection_to_position(det(np.linalg.norm(d), 0.0), RADAR)
        self.assertAlmostEqual(pos[1] - z, h * h / (2 * z), delta=0.01)


class TestNoiseModel(unittest.TestCase):
    def setUp(self):
        self.cfg = default_config().radar_track

    def test_sideways_noise_grows_with_range(self):
        near, far = detection_sigma(det(4.0, 0.0), self.cfg), detection_sigma(det(8.0, 0.0), self.cfg)
        self.assertAlmostEqual(far[0] / near[0], 2.0, places=6)

    def test_depth_noise_never_below_range_noise(self):
        for r in (3.0, 6.0, 11.0):
            self.assertGreaterEqual(detection_sigma(det(r, 0.0), self.cfg)[1], self.cfg.sigma_range_m)

    def test_height_ambiguity_matters_up_close(self):
        self.assertGreater(detection_sigma(det(3.0, 0.0), self.cfg)[1], detection_sigma(det(11.0, 0.0), self.cfg)[1])


class TestChoose(unittest.TestCase):
    def test_no_track_takes_the_strongest(self):
        f = RadarFrame(0.0, [det(5, 0, snr=15), det(8, 10, snr=25)])
        self.assertEqual(choose_detection(f, RADAR, None, 1.5).range_m, 8)

    def test_gate_ignores_a_stronger_far_detection(self):
        f = RadarFrame(0.0, [det(5.0, 0, snr=15), det(9.0, 0, snr=40)])
        expected = detection_to_position(det(5.1, 0), RADAR)
        self.assertEqual(choose_detection(f, RADAR, expected, 1.5).range_m, 5.0)

    def test_nothing_inside_the_gate_is_a_miss(self):
        f = RadarFrame(0.0, [det(9.0, 0)])
        self.assertIsNone(choose_detection(f, RADAR, detection_to_position(det(5, 0), RADAR), 1.5))
        self.assertIsNone(choose_detection(RadarFrame(0.0, []), RADAR, None, 1.5))


class TestKalmanSigma(unittest.TestCase):
    def test_default_behaviour_unchanged(self):
        cfg = KalmanConfig()
        a, b = KalmanFilter(cfg), KalmanFilter(cfg)
        for kf, sigma in ((a, None), (b, cfg.meas_sigma_m)):
            kf.step(0.05, np.array([1.0, 2.0]), sigma)
            kf.step(0.05, np.array([1.1, 2.1]), sigma)
        np.testing.assert_allclose(a.x, b.x)
        np.testing.assert_allclose(a.P, b.P)

    def test_small_sigma_trusts_the_measurement_large_sigma_ignores_it(self):
        def after(sigma):
            kf = KalmanFilter(KalmanConfig())
            kf.step(0.05, np.array([0.0, 0.0]), 0.01)
            kf.step(0.05, np.array([1.0, 0.0]), sigma)       # a jump
            return kf.position[0]
        self.assertGreater(after(0.001), 0.9)
        self.assertLess(after(100.0), 0.1)

    def test_per_axis_sigma_starts_the_covariance(self):
        kf = KalmanFilter(KalmanConfig())
        kf.start(np.zeros(2), np.array([0.1, 0.3]))
        np.testing.assert_allclose(kf.position_sigma, [0.1, 0.3])


class Blanked:
    """A RadarSource wrapper that drops chosen frames: also proves any source plugs in."""
    def __init__(self, inner, drop):
        self.inner, self.drop, self.frame_period_s = inner, set(drop), inner.frame_period_s

    def frames(self):
        for k, f in enumerate(self.inner.frames()):
            yield RadarFrame(f.t, [] if k in self.drop else f.detections)


class TestTrackRadar(unittest.TestCase):
    def setUp(self):
        self.cfg = default_config()
        self.track = lift_throw(generate_throw(self.cfg.synthetic), self.cfg.radar_scene)
        self.radar = SimulatedRadar(self.cfg.radar, self.cfg.radar_scene, self.cfg.cfar, self.track)

    def run_on(self, source):
        out = track_radar(source, self.cfg.radar, self.cfg.radar_scene.radar_pos_m, self.cfg.radar_track)
        truth = np.array([np.interp(out["t"], self.track.t, self.track.pos[:, i]) for i in (0, 2)]).T
        vel = np.array([np.interp(out["t"], self.track.t, self.track.vel[:, i]) for i in (0, 2)]).T
        return out, truth, vel

    def test_follows_the_throw(self):
        self.assertIsInstance(self.radar, RadarSource)
        out, truth, vel = self.run_on(self.radar)
        self.assertTrue(out["active"].all())
        pos_err = np.sqrt(((out["pos"] - truth) ** 2).mean(axis=0))
        self.assertLess(pos_err.max(), 0.10)                                   # measured 5 / 6.5 cm
        vel_err = np.sqrt(((out["vel"][3:] - vel[3:]) ** 2).mean(axis=0))
        self.assertLess(vel_err.max(), 0.5)                                    # measured 0.27 / 0.30 m/s

    def test_filter_beats_raw_detections_sideways(self):
        out, truth, _ = self.run_on(self.radar)
        raw = np.sqrt(np.nanmean((out["meas"][:, 0] - truth[:, 0]) ** 2))
        filt = np.sqrt(np.nanmean((out["pos"][:, 0] - truth[:, 0]) ** 2))
        self.assertLess(filt, raw)

    def test_survives_missed_frames(self):
        out, truth, _ = self.run_on(Blanked(self.radar, drop=[9, 10]))
        self.assertTrue(np.isnan(out["meas"][[9, 10]]).all())
        self.assertTrue(out["active"][9:].all())
        self.assertLess(np.linalg.norm(out["pos"][11] - truth[11]), 0.25)

    def test_track_drops_after_too_many_misses_and_restarts(self):
        out, _, _ = self.run_on(Blanked(self.radar, drop=range(8, 14)))     # 6 misses > max 3
        self.assertFalse(out["active"][12])
        self.assertTrue(out["active"][-1])

    def test_empty_source(self):
        out, _, _ = self.run_on(Blanked(self.radar, drop=range(100)))
        self.assertFalse(out["active"].any())


if __name__ == "__main__":
    unittest.main()
