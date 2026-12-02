"""Tests for the Kalman filter.

Two kinds: exact-maths checks (F and Q built correctly, covariance stays valid)
and behaviour checks on the synthetic throw, where the true path is known."""

import unittest
from dataclasses import replace

import numpy as np

from balltracker.config import KalmanConfig, SyntheticConfig
from balltracker.kalman import KalmanFilter, filter_throw as run_filter
from balltracker.synthetic import generate_throw


class TestMatrices(unittest.TestCase):
    def test_transition_matrix_moves_a_constant_acceleration_ball(self):
        dt = 0.1
        x = np.array([1.0, 2.0, 3.0, 4.0, 0.0, -9.81])
        x_next = KalmanFilter.transition_matrix(dt) @ x
        np.testing.assert_allclose(x_next[:2], [1.0 + 3.0 * dt, 2.0 + 4.0 * dt - 0.5 * 9.81 * dt ** 2])
        np.testing.assert_allclose(x_next[2:4], [3.0, 4.0 - 9.81 * dt])
        np.testing.assert_allclose(x_next[4:], [0.0, -9.81])

    def test_process_noise_is_symmetric_psd_and_scales_with_sigma(self):
        q1 = KalmanFilter(KalmanConfig(process_jerk_sigma=1.0))._process_noise(1 / 240)
        q3 = KalmanFilter(KalmanConfig(process_jerk_sigma=3.0))._process_noise(1 / 240)
        np.testing.assert_allclose(q1, q1.T)
        self.assertGreaterEqual(np.linalg.eigvalsh(q1).min(), -1e-18)
        np.testing.assert_allclose(q3, 9 * q1)
        np.testing.assert_allclose(q1[0, 1], 0)        # x motion doesn't couple to y velocity

    def test_covariance_stays_valid_over_a_whole_throw(self):
        kf = KalmanFilter(KalmanConfig())
        th = generate_throw()
        for _, _, z in th.measurements():
            kf.step(th.dt, z)
            np.testing.assert_allclose(kf.P, kf.P.T, atol=1e-12)
            self.assertGreater(np.linalg.eigvalsh(kf.P).min(), -1e-12)


class TestBasicBehaviour(unittest.TestCase):
    def test_update_pulls_estimate_toward_measurement_and_shrinks_uncertainty(self):
        kf = KalmanFilter(KalmanConfig())
        kf.start(np.array([0.0, 0.0]))
        kf.predict(1 / 240)
        sigma_before = kf.position_sigma.copy()
        kf.update(np.array([0.02, 0.0]))
        self.assertGreater(kf.position[0], 0.0)
        self.assertLess(kf.position[0], 0.02)          # between prediction and measurement
        self.assertTrue(np.all(kf.position_sigma < sigma_before))

    def test_no_track_until_first_detection(self):
        kf = KalmanFilter(KalmanConfig())
        self.assertFalse(kf.step(1 / 240, None))
        self.assertTrue(kf.step(1 / 240, np.array([1.0, 1.0])))
        np.testing.assert_allclose(kf.position, [1.0, 1.0])

    def test_track_dropped_after_too_many_misses_then_restarts(self):
        cfg = KalmanConfig(max_missed_frames=5)
        kf = KalmanFilter(cfg)
        kf.step(0.01, np.array([0.0, 0.0]))
        for _ in range(5):
            self.assertTrue(kf.step(0.01, None))        # 5 misses are tolerated
        self.assertFalse(kf.step(0.01, None))           # the 6th drops the track
        self.assertTrue(kf.step(0.01, np.array([5.0, 5.0])))
        np.testing.assert_allclose(kf.position, [5.0, 5.0])
        self.assertEqual(kf.missed, 0)

    def test_uncertainty_grows_while_blind_and_shrinks_when_ball_returns(self):
        kf = KalmanFilter(KalmanConfig())
        th = generate_throw(replace(SyntheticConfig(), dropout_rate=0, n_dropout_bursts=0))
        for _, _, z in list(th.measurements())[:100]:
            kf.step(th.dt, z)
        s0 = kf.position_sigma[0]
        for _ in range(10):
            kf.step(th.dt, None)
        s_blind = kf.position_sigma[0]
        kf.step(th.dt, th.meas[110])
        self.assertGreater(s_blind, s0)
        self.assertLess(kf.position_sigma[0], s_blind)

    def test_predict_ahead_does_not_change_state(self):
        kf = KalmanFilter(KalmanConfig())
        kf.start(np.array([1.0, 2.0]))
        x, P = kf.x.copy(), kf.P.copy()
        kf.predict_ahead(0.2)
        kf.predicted_path(0.4)
        np.testing.assert_array_equal(kf.x, x)
        np.testing.assert_array_equal(kf.P, P)


class TestOnSyntheticThrow(unittest.TestCase):
    def test_filtered_path_is_closer_to_truth_than_raw_detections(self):
        th = generate_throw(replace(SyntheticConfig(), noise_sigma_m=0.01))
        out = run_filter(th, KalmanConfig(meas_sigma_m=0.01))
        raw_err = np.linalg.norm(th.meas - th.true_pos, axis=1)[th.detected]
        i = np.arange(th.n_frames)
        warm = i >= 40                                       # skip the start-up transient
        filt_err = np.linalg.norm(out["pos"] - th.true_pos, axis=1)
        self.assertLess(np.nanmean(filt_err[warm]), 0.7 * raw_err.mean())

    def test_learns_gravity(self):
        th = generate_throw(replace(SyntheticConfig(), drag_per_m=0.0, noise_sigma_m=0.005))
        out = run_filter(th, KalmanConfig(meas_sigma_m=0.005))
        late_ay = np.nanmedian(out["acc"][th.n_frames // 2:, 1])
        self.assertAlmostEqual(late_ay, -9.81, delta=1.0)

    def test_estimates_velocity(self):
        th = generate_throw(replace(SyntheticConfig(), noise_sigma_m=0.005))
        out = run_filter(th, KalmanConfig(meas_sigma_m=0.005))
        err = np.linalg.norm(out["vel"] - th.true_vel, axis=1)[60:]
        self.assertLess(np.nanmedian(err), 0.3)               # m/s, out of a ~6 m/s throw

    def test_survives_dropout_gaps_and_keeps_track(self):
        th = generate_throw()
        out = run_filter(th)
        self.assertTrue(np.all(out["active"][th.detected.argmax():]), "track must never drop")
        miss_pos = ~th.detected & th.in_frame & out["active"]
        gap_err = np.linalg.norm(out["pos"] - th.true_pos, axis=1)[miss_pos & (np.arange(th.n_frames) > 40)]
        self.assertLess(np.nanmax(gap_err), 0.08)             # within 8 cm even through a 12-frame gap

    def test_prediction_150ms_ahead_is_accurate(self):
        # The thing the gimbal actually needs: predicted at t vs truth at t + 150 ms.
        cfg = replace(SyntheticConfig(), noise_sigma_m=0.008)
        th = generate_throw(cfg)
        kf = KalmanFilter(KalmanConfig(meas_sigma_m=0.008))
        lead, k = 0.15, int(round(0.15 * th.fps))
        errs = []
        for i, _, z in th.measurements():
            kf.step(th.dt, z)
            if kf.active and i >= 60 and i + k < th.n_frames:
                errs.append(np.linalg.norm(kf.predict_ahead(lead) - th.true_pos[i + k]))
        self.assertLess(np.median(errs), 0.06)                # median under 6 cm

    def test_nis_is_statistically_consistent(self):
        # If R and Q describe reality, NIS averages ~2 (two measured numbers).
        th = generate_throw(replace(SyntheticConfig(), drag_per_m=0.0, noise_sigma_m=0.01,
                                    dropout_rate=0.0, n_dropout_bursts=0))
        kf = KalmanFilter(KalmanConfig(meas_sigma_m=0.01, process_jerk_sigma=1.0))
        nis = []
        for i, _, z in th.measurements():
            if not kf.active:
                kf.step(th.dt, z)
                continue
            kf.predict(th.dt)
            nis.append(kf.update(z))
        self.assertAlmostEqual(np.mean(nis[20:]), 2.0, delta=0.6)


if __name__ == "__main__":
    unittest.main()
