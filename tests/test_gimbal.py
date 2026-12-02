"""Tests for the camera model and the simulated gimbal."""

import math
import unittest
from dataclasses import replace

import numpy as np

from balltracker.config import GimbalConfig
from balltracker.gimbal import CameraModel, Gimbal, SimulatedGimbal, angle_distance_deg

CAM = CameraModel(1280, 720, 66.0)
DT = 1 / 240


def run(gimbal, t_end, command_fn=None, dt=DT):
    # Step a gimbal forward in time, optionally issuing a command each step.
    #
    # Parameters:
    #     gimbal:     the gimbal to drive.
    #     t_end:      stop time in seconds.
    #     command_fn: None, or a function t -> (pan, tilt) called every step.
    #     dt:         step length in seconds.
    # Input: a gimbal, a duration and an optional command source.
    # Output: list of (t, pan, tilt), one entry per step including t = 0.
    log = []
    for i in range(int(round(t_end / dt)) + 1):
        t = i * dt
        if command_fn is not None:
            gimbal.command(*command_fn(t), t)
        log.append((t, *gimbal.update(t)))
    return log


class TestCameraModel(unittest.TestCase):
    def test_image_centre_is_zero_angle(self):
        pan, tilt = CAM.pixel_to_angles(640, 360)
        self.assertAlmostEqual(pan, 0.0)
        self.assertAlmostEqual(tilt, 0.0)

    def test_image_edge_is_half_the_field_of_view(self):
        self.assertAlmostEqual(CAM.pixel_to_angles(1280, 360)[0], 33.0, places=6)
        self.assertAlmostEqual(CAM.pixel_to_angles(0, 360)[0], -33.0, places=6)
        self.assertAlmostEqual(CAM.pixel_to_angles(640, 0)[1], CAM.vfov_deg / 2, places=6)

    def test_signs_right_is_positive_pan_up_is_positive_tilt(self):
        pan, tilt = CAM.pixel_to_angles(900, 100)         # right of centre, ABOVE centre (small v)
        self.assertGreater(pan, 0)
        self.assertGreater(tilt, 0)
        pan, tilt = CAM.pixel_to_angles(100, 600)
        self.assertLess(pan, 0)
        self.assertLess(tilt, 0)

    def test_round_trip(self):
        for u, v in [(0, 0), (1280, 720), (333.3, 501.7), (640, 360)]:
            np.testing.assert_allclose(CAM.angles_to_pixel(*CAM.pixel_to_angles(u, v)), [u, v], atol=1e-9)

    def test_vertical_fov_for_16_9(self):
        # By hand: f = 640 / tan(33 deg) = 985.5 px, so vfov = 2 * atan(360 / 985.5) = 40.1 deg.
        self.assertAlmostEqual(CAM.focal_px, 985.5, delta=0.1)
        self.assertAlmostEqual(CAM.vfov_deg, 40.13, delta=0.02)

    def test_angular_radius_small_angle(self):
        # 10 px at f ~ 986 px is ~0.58 deg.
        self.assertAlmostEqual(CAM.angular_radius_deg(10), math.degrees(10 / CAM.focal_px), delta=0.001)

    def test_angle_distance(self):
        self.assertAlmostEqual(angle_distance_deg((0, 0), (3, 4)), 5.0)


class TestSimulatedGimbal(unittest.TestCase):
    def cfg(self, delay_ms=100.0, slew=200.0):
        # GimbalConfig with chosen delay and slew limit.
        return replace(GimbalConfig(), delay_ms=delay_ms, max_slew_dps=slew)

    def test_abstract_base_cannot_be_instantiated(self):
        with self.assertRaises(TypeError):
            Gimbal()

    def test_does_not_move_until_the_command_arrives(self):
        g = SimulatedGimbal(self.cfg(delay_ms=100))
        log = run(g, 0.2, lambda t: (10.0, 0.0) if t >= 0 else (0, 0))
        # Only the first command (issued at t=0) matters for this check: nothing
        # can move before t = 0.1 s.
        for t, pan, _ in log:
            if t < 0.1 - 1e-9:
                self.assertEqual(pan, 0.0, f"moved at t={t} before the delay elapsed")
        self.assertGreater(log[-1][1], 0.0)

    def test_speed_never_exceeds_the_slew_limit(self):
        g = SimulatedGimbal(self.cfg(delay_ms=0, slew=100))
        log = np.array(run(g, 1.0, lambda t: (50.0, -30.0)))
        speed = np.abs(np.diff(log[:, 1:], axis=0)) / DT
        self.assertLessEqual(speed.max(), 100 + 1e-9)

    def test_reaches_target_in_distance_over_speed(self):
        g = SimulatedGimbal(self.cfg(delay_ms=0, slew=100))
        log = run(g, 1.0, lambda t: (30.0, 0.0))
        t_reach = next(t for t, pan, _ in log if abs(pan - 30.0) < 1e-9)
        self.assertAlmostEqual(t_reach, 0.30, delta=2 * DT)      # 30 deg at 100 deg/s

    def test_axes_are_limited_independently(self):
        g = SimulatedGimbal(self.cfg(delay_ms=0, slew=100))
        log = run(g, 0.2, lambda t: (10.0, 10.0))
        t, pan, tilt = log[-1]
        self.assertAlmostEqual(pan, 10.0)       # both done by 0.1 s: a diagonal isn't slower
        self.assertAlmostEqual(tilt, 10.0)

    def test_does_not_overshoot(self):
        g = SimulatedGimbal(self.cfg(delay_ms=0, slew=500))
        log = np.array(run(g, 0.5, lambda t: (7.0, -3.0)))
        self.assertLessEqual(log[:, 1].max(), 7.0 + 1e-12)
        self.assertGreaterEqual(log[:, 2].min(), -3.0 - 1e-12)

    def test_chasing_a_moving_target_lags_by_about_delay_times_speed(self):
        # Target sweeps at 50 deg/s; commands always say "where it is NOW".
        # They arrive 0.1 s late, by which time it has moved 5 deg further,
        # and the gimbal (fast enough) holds the old position -> ~5 deg lag.
        speed = 50.0
        g = SimulatedGimbal(self.cfg(delay_ms=100, slew=200))
        log = run(g, 1.0, lambda t: (speed * t, 0.0))
        t, pan, _ = log[-1]
        self.assertAlmostEqual(speed * t - pan, 5.0, delta=0.3)

    def test_lag_grows_when_target_outruns_the_slew_limit(self):
        g = SimulatedGimbal(self.cfg(delay_ms=0, slew=40))
        t, pan, _ = run(g, 1.0, lambda t: (100.0 * t, 0.0))[-1]
        self.assertAlmostEqual(pan, 40.0, delta=0.5)             # stuck at its top speed

    def test_commands_apply_in_order_newest_wins(self):
        g = SimulatedGimbal(self.cfg(delay_ms=50, slew=1000))
        g.update(0.0)
        g.command(10.0, 0.0, 0.0)
        g.command(-10.0, 0.0, 0.01)
        for i in range(1, 100):
            g.update(i * DT)
        self.assertAlmostEqual(g.pan, -10.0)

    def test_time_must_not_go_backwards(self):
        g = SimulatedGimbal(self.cfg())
        g.update(1.0)
        with self.assertRaises(ValueError):
            g.update(0.5)

    def test_initial_angles_respected(self):
        g = SimulatedGimbal(self.cfg(), initial=(12.0, -4.0))
        self.assertEqual(g.update(0.0), (12.0, -4.0))


if __name__ == "__main__":
    unittest.main()
