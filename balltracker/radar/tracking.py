"""R7: radar detections -> Kalman filter.

WHAT A DETECTION IS, GEOMETRICALLY
  (range R, angle theta) with  sin(theta) = dx / R,  and dx = ball x - radar x.
  The antenna row is horizontal, so it measures nothing about height. Range mixes
  height (dy) and depth (dz):  R^2 = dx^2 + dy^2 + dz^2.

  So a detection gives x exactly (dx = R sin(theta)) but depth only if we assume the
  height. We assume dy = 0 (the ball is at the radar's height):
        x = radar_x + R * sin(theta)
        z = radar_z + sqrt(R^2 - dx^2)
  If the ball is really h above the radar, true dz = sqrt(R^2 - dx^2 - h^2), so our z
  is too large by about h^2 / (2 z): 8 cm for h = 1 m at 6 m. Not zero, but small, and
  we tell the filter about it through its noise (below).

  Consequence: the filter tracks (x, z), the ground-plane view from above. The camera
  tracks (x, y), the view from the front. Only radar sees depth; only camera sees height.

MEASUREMENT NOISE (the Kalman R matrix, rebuilt for every detection)
  x:  an angle error of sigma_theta moves the point sideways by R * sigma_theta, so it
      GROWS with range (cos(theta) factor: the row sees sin(theta)).
  z:  the range error, plus the height ambiguity h^2 / (2 z) (shrinks with range).
  Independent errors add in variance:  sigma_z^2 = sigma_R^2 + (h^2 / 2z)^2.
  Same idea as the camera filter, but R now depends on where the ball is.

WHICH DETECTION? A frame may hold several (a false alarm, a second object). With a
track active we take the strongest one within `gate_m` of where the filter predicts the
ball; none that close = a miss (predict only). With no track, the strongest.

NOT USED YET: the Doppler speed. It is the radar's best measurement, but it is a
projection of the 3D velocity onto the line of sight, which involves the unseen height
(an extended Kalman filter would use it). We report it and test it separately.
"""

from __future__ import annotations

import numpy as np

from ..config import RadarConfig, RadarTrackConfig
from ..kalman import KalmanFilter
from .interface import Detection, RadarFrame, RadarSource


def detection_to_position(det: Detection, radar_pos) -> np.ndarray:
    # Convert (range, angle) to a position in the (x, z) plane, assuming the ball is at
    # the radar's height (see the module notes).
    #
    # Parameters:
    #     det:       one detection (range_m, angle_deg).
    #     radar_pos: (3,) radar position (x, y, z) in metres.
    # Input: a detection and where the radar is.
    # Output: (2,) array [x, z] in metres, world axes.
    dx = det.range_m * np.sin(np.radians(det.angle_deg))
    dz = np.sqrt(max(det.range_m ** 2 - dx ** 2, 0.0))
    return np.array([radar_pos[0] + dx, radar_pos[2] + dz])


def detection_sigma(det: Detection, cfg: RadarTrackConfig) -> np.ndarray:
    # Measurement noise (standard deviation, metres) of the (x, z) position of a detection.
    #
    # Parameters:
    #     det: the detection (its range and angle set the noise).
    #     cfg: sigma_range_m, sigma_angle_deg, assumed_height_m.
    # Input: a detection.
    # Output: (2,) array [sigma_x, sigma_z] (see the module notes for the reasoning).
    theta = np.radians(det.angle_deg)
    sigma_x = det.range_m * np.radians(cfg.sigma_angle_deg) * max(np.cos(theta), 0.2)
    dz = max(det.range_m * np.cos(theta), 0.5)
    sigma_z = np.hypot(cfg.sigma_range_m, cfg.assumed_height_m ** 2 / (2.0 * dz))
    return np.array([sigma_x, sigma_z])


def choose_detection(frame: RadarFrame, radar_pos, expected: np.ndarray | None,
                     gate_m: float) -> Detection | None:
    # Pick the detection that is the ball, if any.
    #
    # Parameters:
    #     frame:     the radar frame.
    #     radar_pos: (3,) radar position.
    #     expected:  (2,) where the filter predicts the ball (x, z), or None if no track.
    #     gate_m:    farthest a detection may be from `expected` to be accepted.
    # Input: a frame and the filter's expectation.
    # Output: the strongest (highest snr) acceptable Detection, or None.
    pool = frame.detections
    if expected is not None:
        pool = [d for d in pool if np.linalg.norm(detection_to_position(d, radar_pos) - expected) <= gate_m]
    return max(pool, key=lambda d: d.snr_db) if pool else None


def track_radar(source: RadarSource, rcfg: RadarConfig, radar_pos, cfg: RadarTrackConfig) -> dict[str, np.ndarray]:
    # Run a fresh Kalman filter over every frame of a radar source.
    #
    # Parameters:
    #     source:    anything implementing RadarSource (simulated now, a TI board later).
    #     rcfg:      radar settings (to time-stamp frames at the middle of their chirps).
    #     radar_pos: (3,) radar position.
    #     cfg:       RadarTrackConfig (noise model, gate, filter settings).
    # Input: a stream of radar frames.
    # Output: dict of arrays, one row per frame (NaN = unknown):
    #         t (K,), meas (K, 2) raw [x, z] position of the chosen detection,
    #         pos / vel / sigma (K, 2) filter outputs [x, z], and active (K,) bool.
    kf = KalmanFilter(cfg.kalman)
    keys = ("meas", "pos", "vel", "sigma")
    rows: dict[str, list] = {k: [] for k in ("t", "active", *keys)}
    nan2 = np.full(2, np.nan)
    previous_t = None
    half_frame = rcfg.n_chirps / 2.0 * rcfg.chirp_period_s
    for frame in source.frames():
        t = frame.t + half_frame
        dt = source.frame_period_s if previous_t is None else t - previous_t
        previous_t = t
        expected = kf.predict_ahead(dt) if kf.active else None
        det = choose_detection(frame, radar_pos, expected, cfg.gate_m)
        z = detection_to_position(det, radar_pos) if det else None
        sigma = detection_sigma(det, cfg) if det else None
        active = kf.step(dt, z, sigma)
        rows["t"].append(t)
        rows["active"].append(active)
        rows["meas"].append(z if z is not None else nan2)
        rows["pos"].append(kf.position if active else nan2)
        rows["vel"].append(kf.velocity if active else nan2)
        rows["sigma"].append(kf.position_sigma if active else nan2)
    return {"t": np.array(rows["t"]), "active": np.array(rows["active"], dtype=bool),
            **{k: np.array(rows[k], dtype=float).reshape(-1, 2) for k in keys}}
