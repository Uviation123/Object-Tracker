"""Stage 5: where should the gimbal point? Two strategies, compared fairly.

    CHASE    aim at where the ball IS now (the Kalman-filtered position).
    PREDICT  aim at where the ball WILL BE after the gimbal's delay
             (kf.predict_ahead(lead)).

Why predict wins: a command takes `delay_ms` to arrive, and then the gimbal
still has to turn. By the time it points where the ball WAS, the ball has moved
on. Chase is therefore always behind by roughly (ball speed x delay). Predict
aims `lead` seconds ahead, so the gimbal arrives just as the ball does.

FAIR COMPARISON: both modes run on the SAME filter output in the SAME pass,
each driving its own SimulatedGimbal with identical settings. The only
difference between them is the target they choose.
"""

from __future__ import annotations

import numpy as np

from .calibration import PixelScale
from .config import AimingConfig, GimbalConfig, KalmanConfig
from .gimbal import CameraModel, SimulatedGimbal
from .kalman import KalmanFilter

MODES = ("chase", "predict")


def lookahead_s(gimbal_cfg: GimbalConfig, aiming_cfg: AimingConfig) -> float:
    # How far ahead "predict" mode aims, in seconds.
    #
    # An explicit aiming_cfg.lookahead_ms wins. Otherwise it is automatic:
    # the gimbal's command delay, clamped into [min_lookahead_ms, max_lookahead_ms].
    #
    # Why exactly the delay: a command sent now takes effect `delay` later, so
    # aiming `delay` ahead makes it land on the ball just as it arrives. Sweeping
    # the lead on a synthetic throw (100 ms delay) gave mean errors of
    # 3.2 deg at 50 ms, 0.3 deg at 100 ms, 1.6 deg at 125 ms, 3.2 deg at 150 ms:
    # a sharp minimum at lead = delay. Extra "slew allowance" only adds error
    # while the gimbal is fast enough to keep up with the ball.
    # The clamp stops the filter extrapolating far into the future, where its
    # prediction is least reliable.
    #
    # Parameters:
    #     gimbal_cfg: uses delay_ms.
    #     aiming_cfg: uses lookahead_ms, min_lookahead_ms, max_lookahead_ms.
    # Input: the two config sections.
    # Output: the lead time in seconds as a float.
    if aiming_cfg.lookahead_ms is not None:
        return aiming_cfg.lookahead_ms / 1000.0
    return float(np.clip(gimbal_cfg.delay_ms, aiming_cfg.min_lookahead_ms, aiming_cfg.max_lookahead_ms)) / 1000.0


def target_position(mode: str, kf: KalmanFilter, lead_s: float) -> np.ndarray:
    # The point (in metres) the gimbal should aim at, for a given strategy.
    #
    # Parameters:
    #     mode:   "chase" or "predict".
    #     kf:     an ACTIVE Kalman filter.
    #     lead_s: look-ahead in seconds (used by "predict" only).
    # Input: a strategy name, the filter and the lead time.
    # Output: (2,) target position (x, y) in metres.
    if mode == "chase":
        return kf.position
    if mode == "predict":
        return kf.predict_ahead(lead_s)
    raise ValueError(f"unknown aiming mode {mode!r}; expected one of {MODES}")


class DualAimer:
    """One Kalman filter feeding two gimbals, one per aiming mode."""

    def __init__(self, kalman_cfg: KalmanConfig, gimbal_cfg: GimbalConfig, aiming_cfg: AimingConfig,
                 camera: CameraModel, scale: PixelScale):
        # Parameters:
        #     kalman_cfg, gimbal_cfg, aiming_cfg: config sections.
        #     camera: converts pixels to gimbal angles.
        #     scale:  converts metres (Kalman units) to pixels.
        # Input: configs and the two conversion objects.
        # Output: an aimer with no track yet. Call step() once per frame.
        self.kf = KalmanFilter(kalman_cfg)
        self.gimbal_cfg = gimbal_cfg
        self.camera = camera
        self.scale = scale
        self.lead_s = lookahead_s(gimbal_cfg, aiming_cfg)
        self.gimbals: dict[str, SimulatedGimbal] = {}      # created at the first track

    def _angles_for(self, mode: str) -> tuple[float, float]:
        # Target direction (pan, tilt) in degrees for one mode.
        #
        # Parameters:
        #     mode: "chase" or "predict".
        # Input: a mode name (the filter must be active).
        # Output: (pan, tilt) in degrees.
        xy = target_position(mode, self.kf, self.lead_s)
        return self.camera.pixel_to_angles(*self.scale.to_pixels(xy))

    def step(self, t: float, dt: float, z: np.ndarray | None) -> dict[str, tuple[float, float]] | None:
        # Process one frame: update the filter, command both gimbals, advance them.
        #
        # Parameters:
        #     t:  time of this frame in seconds.
        #     dt: seconds since the previous frame.
        #     z:  (2,) measured position in metres, or None if not detected.
        # Input: the frame time and its detection.
        # Output: {"chase": (pan, tilt), "predict": (pan, tilt)} (where each
        #         gimbal points now, in degrees), or None while there is no
        #         track yet.
        if not self.kf.step(dt, z):
            return None
        for mode in MODES:
            target = self._angles_for(mode)
            if mode not in self.gimbals:                  # start aimed at the ball
                self.gimbals[mode] = SimulatedGimbal(self.gimbal_cfg, initial=target)
                self.gimbals[mode].update(t)
            self.gimbals[mode].command(*target, t)
        return {mode: self.gimbals[mode].update(t) for mode in MODES}
