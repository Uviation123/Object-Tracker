"""R1a: the 3D world the SIMULATED radar looks at.

The existing fake throw is 2D (x right, y up). A radar measures distance along
its line of sight, and a ball flying purely across the view has almost no speed
toward the radar. So we lift the throw into 3D by adding a depth that changes
at constant speed:  z(t) = z0 + vz * t.  synthetic.py stays untouched.

Axes: x right, y up, z away from the camera. The radar sits at `radar_pos`
(next to the camera) and its antenna row runs along x.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import RadarSceneConfig
from ..synthetic import SyntheticThrow


@dataclass
class BallTrack3D:
    """The ball's true 3D path, sampled at the throw's frame times."""
    t: np.ndarray        # (N,) seconds
    pos: np.ndarray      # (N, 3) metres
    vel: np.ndarray      # (N, 3) m/s

    @property
    def duration(self) -> float:
        # Parameters: none. Input: nothing. Output: seconds from first to last sample.
        return float(self.t[-1])

    def state_at(self, t: float) -> tuple[np.ndarray, np.ndarray] | None:
        # Ball position and velocity at any time, by linear interpolation.
        #
        # Parameters:
        #     t: seconds since the throw started.
        # Input: a time.
        # Output: (pos (3,), vel (3,)), or None if the ball is not in flight at t.
        if t < self.t[0] or t > self.t[-1]:
            return None
        pos = np.array([np.interp(t, self.t, self.pos[:, k]) for k in range(3)])
        vel = np.array([np.interp(t, self.t, self.vel[:, k]) for k in range(3)])
        return pos, vel


def lift_throw(throw: SyntheticThrow, cfg: RadarSceneConfig) -> BallTrack3D:
    # Turn the 2D fake throw into a 3D path by adding constant-speed depth.
    #
    # Parameters:
    #     throw: the 2D throw (true_pos / true_vel, y up).
    #     cfg:   uses ball_z0_m and ball_vz_mps.
    # Input: the throw and the scene settings.
    # Output: a BallTrack3D with the same time stamps as the throw.
    z = cfg.ball_z0_m + cfg.ball_vz_mps * throw.t
    pos = np.column_stack([throw.true_pos, z])
    vel = np.column_stack([throw.true_vel, np.full(throw.n_frames, cfg.ball_vz_mps)])
    return BallTrack3D(t=throw.t.copy(), pos=pos, vel=vel)


def radar_frame_times(track: BallTrack3D, frame_rate_hz: float) -> np.ndarray:
    # Start time of every radar frame that overlaps the throw.
    #
    # Parameters:
    #     track:         the ball path (only its duration is used).
    #     frame_rate_hz: radar frames per second.
    # Input: path and rate.
    # Output: (K,) seconds, 0, 1/rate, 2/rate, ... up to the end of the throw.
    return np.arange(0.0, track.duration, 1.0 / frame_rate_hz)


def true_polar(pos: np.ndarray, vel: np.ndarray, radar_pos) -> tuple[float, float, float]:
    # The ground truth a perfect radar would report for one target.
    #
    # Parameters:
    #     pos, vel:  (3,) target position (m) and velocity (m/s).
    #     radar_pos: (3,) radar position (m).
    # Input: where the target is and how it moves.
    # Output: (range_m, speed_toward_radar_mps, angle_deg).
    #   range = straight-line distance.
    #   speed is positive when the target APPROACHES (range shrinking).
    #   angle = arcsin(dx / range): the angle the antenna row (along x) can
    #   actually measure, positive toward +x. It is NOT atan2(dx, dz): the row
    #   only sees dx / range (the "direction cosine"); height is invisible to it.
    d = np.asarray(pos, float) - np.asarray(radar_pos, float)
    r = float(np.linalg.norm(d))
    toward = float(-np.dot(d, vel) / r)
    angle = float(np.degrees(np.arcsin(d[0] / r)))
    return r, toward, angle
