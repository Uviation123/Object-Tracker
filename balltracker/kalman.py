"""Stage 3: Kalman filter that smooths ball detections and predicts the future.

WHAT IT DOES
    The detector gives noisy (x, y) positions, sometimes missing. The filter
    keeps a running best guess of where the ball is, how fast it moves and how
    it accelerates, plus how UNSURE it is about that guess.

STATE (everything in metres and seconds, world coords with y pointing UP)
        x = [ x, y, vx, vy, ax, ay ]
    Acceleration is part of the state, so gravity is LEARNED (ay should settle
    near -9.81) instead of hard-coded. That also lets it absorb air drag.

THE TWO STEPS, repeated every frame
    predict:  x <- F x                      "where should the ball be by now?"
              P <- F P F^T + Q              uncertainty GROWS (Q = model doubt)
    update:   y = z - H x                   innovation: measurement vs prediction
              S = H P H^T + R               how big a surprise is normal
              K = P H^T S^-1                Kalman gain: 0 = ignore the
                                            measurement, 1 = trust it fully
              x <- x + K y                  nudge the state toward the measurement
              P <- (I - K H) P              uncertainty SHRINKS

    A missed detection is simply "predict without update": the uncertainty keeps
    growing, so the filter honestly gets less sure while the ball is hidden.

MATRICES
    F  constant-acceleration motion over a step dt (built from the real dt, so
       it is correct at 30, 120 or 240 fps):
           pos += vel*dt + acc*dt^2/2,   vel += acc*dt,   acc unchanged
    H  we only MEASURE position, so H just picks x and y out of the state.
    R  measurement noise = meas_sigma_m^2 on each axis (how jittery detections are).
    Q  process noise. We admit the acceleration isn't perfectly constant (drag,
       spin, a bounce) by letting it do a random walk: its rate of change
       ("jerk") is white noise with strength process_jerk_sigma. Integrating
       that through F gives the dt^5/20, dt^4/8 ... terms in _process_noise().
       Bigger Q = trusts new measurements more (responsive but noisy);
       smaller Q = smoother but lags behind real changes.
"""

from __future__ import annotations

import numpy as np

from .config import KalmanConfig


class KalmanFilter:
    def __init__(self, cfg: KalmanConfig):
        # Parameters:
        #     cfg: noise levels and the max number of consecutive misses.
        # Input: a KalmanConfig.
        # Output: an empty filter (no track yet). Feed it with step().
        self.cfg = cfg
        self.x = np.zeros(6)          # state [x, y, vx, vy, ax, ay]
        self.P = np.eye(6)            # state covariance (uncertainty)
        self.active = False           # True once a track has started
        self.missed = 0               # consecutive frames without a detection
        self._H = np.zeros((2, 6))
        self._H[0, 0] = self._H[1, 1] = 1.0
        self._R = np.eye(2) * cfg.meas_sigma_m ** 2

    # ------------------------------------------------------------- matrices

    @staticmethod
    def transition_matrix(dt: float) -> np.ndarray:
        # F: constant-acceleration motion over `dt` seconds.
        #
        # Parameters:
        #     dt: time step in seconds.
        # Input: a step length.
        # Output: (6, 6) matrix such that x_next = F @ x.
        I = np.eye(2)
        Z = np.zeros((2, 2))
        return np.block([[I, dt * I, 0.5 * dt ** 2 * I],
                         [Z, I, dt * I],
                         [Z, Z, I]])

    def _process_noise(self, dt: float) -> np.ndarray:
        # Q for a "white-noise jerk" model, one 3x3 block per axis.
        #
        # Parameters:
        #     dt: time step in seconds.
        # Input: a step length.
        # Output: (6, 6) process-noise covariance, in the [x, y, vx, vy, ax, ay] order.
        q = self.cfg.process_jerk_sigma ** 2
        block = q * np.array([[dt ** 5 / 20, dt ** 4 / 8, dt ** 3 / 6],
                              [dt ** 4 / 8, dt ** 3 / 3, dt ** 2 / 2],
                              [dt ** 3 / 6, dt ** 2 / 2, dt]])
        Q = np.zeros((6, 6))
        for axis in (0, 1):                      # 0 = x motion, 1 = y motion
            idx = [axis, axis + 2, axis + 4]     # that axis's pos, vel, acc rows
            Q[np.ix_(idx, idx)] = block
        return Q

    # ---------------------------------------------------------------- core

    @staticmethod
    def _sigma_vec(sigma) -> np.ndarray:
        # Per-axis measurement std as a (2,) array: a number applies to both axes.
        return np.broadcast_to(np.asarray(sigma, dtype=float), (2,)).copy()

    def start(self, z: np.ndarray, sigma=None) -> None:
        # Begin a new track at a first detection.
        #
        # Position is known to within the detector noise. Velocity and
        # acceleration are completely unknown, so they start at 0 with a LARGE
        # uncertainty; the first few measurements then pin them down quickly.
        #
        # Parameters:
        #     z:     (2,) first measured position (x, y) in metres.
        #     sigma: this measurement's noise std, number or (2,) in metres;
        #            None = cfg.meas_sigma_m (the camera case).
        # Input: one position.
        # Output: nothing; sets x, P, active and clears the miss counter.
        self.x = np.zeros(6)
        self.x[:2] = z
        pos_var = (self._sigma_vec(sigma) ** 2).tolist() if sigma is not None else [self.cfg.meas_sigma_m ** 2] * 2
        self.P = np.diag(pos_var
                         + [self.cfg.init_vel_sigma ** 2] * 2
                         + [self.cfg.init_acc_sigma ** 2] * 2)
        self.active = True
        self.missed = 0

    def predict(self, dt: float) -> None:
        # Move the estimate forward `dt` seconds and grow the uncertainty.
        #
        # Parameters:
        #     dt: time since the last step, in seconds.
        # Input: a step length.
        # Output: nothing; updates x and P in place.
        F = self.transition_matrix(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self._process_noise(dt)

    def update(self, z: np.ndarray, sigma=None) -> float:
        # Correct the prediction with a measurement.
        #
        # Uses the Joseph form for the covariance update. It is algebraically
        # the same as (I - K H) P but stays symmetric and positive-definite
        # despite rounding error, which matters over long runs.
        #
        # Parameters:
        #     z:     (2,) measured position (x, y) in metres.
        #     sigma: this measurement's noise std (number or (2,), metres); None = the
        #            fixed cfg.meas_sigma_m. A radar's noise changes with range, so
        #            R is rebuilt per measurement: R = diag(sigma^2).
        # Input: one position.
        # Output: the NIS (normalised innovation squared), y^T S^-1 y, as a
        #         float. For a healthy filter it averages ~2 (the number of
        #         measured values); much larger means the model or noise
        #         settings don't fit the data. Updates x and P in place.
        R = self._R if sigma is None else np.diag(self._sigma_vec(sigma) ** 2)
        y = np.asarray(z, dtype=float) - self._H @ self.x
        S = self._H @ self.P @ self._H.T + R
        K = np.linalg.solve(S, self._H @ self.P).T          # = P H^T S^-1 (S symmetric)
        self.x = self.x + K @ y
        IKH = np.eye(6) - K @ self._H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T
        return float(y @ np.linalg.solve(S, y))

    def step(self, dt: float, z: np.ndarray | None, sigma=None) -> bool:
        # Process one video frame: predict, then update if a detection exists.
        #
        # Track life cycle: the first detection starts a track. Each missed
        # frame is predict-only. After `max_missed_frames` misses in a row the
        # track is dropped (the estimate has drifted too far to trust) and the
        # next detection starts a fresh one.
        #
        # Parameters:
        #     dt: seconds since the previous frame (1 / fps).
        #     z:  (2,) measured position in metres, or None if nothing was found.
        #     sigma: noise std of this measurement (see update); None = fixed config value.
        # Input: the frame's time step and its detection (or None).
        # Output: True if a track is active after this frame, else False.
        if not self.active:
            if z is not None:
                self.start(z, sigma)
            return self.active
        self.predict(dt)
        if z is None:
            self.missed += 1
            if self.missed > self.cfg.max_missed_frames:
                self.active = False
        else:
            self.update(z, sigma)
            self.missed = 0
        return self.active

    # ------------------------------------------------------------ outputs

    @property
    def position(self) -> np.ndarray:
        # Current estimated position (x, y) in metres (a copy).
        return self.x[:2].copy()

    @property
    def velocity(self) -> np.ndarray:
        # Current estimated velocity (vx, vy) in m/s (a copy).
        return self.x[2:4].copy()

    @property
    def acceleration(self) -> np.ndarray:
        # Current estimated acceleration (ax, ay) in m/s^2 (a copy).
        # ay is the filter's estimate of gravity (about -9.81 for a throw).
        return self.x[4:].copy()

    @property
    def position_sigma(self) -> np.ndarray:
        # Standard deviation of the position estimate (sigma_x, sigma_y) in metres.
        return np.sqrt(np.diag(self.P)[:2])

    def predict_ahead(self, lead_s: float) -> np.ndarray:
        # Where will the ball be `lead_s` seconds from now? Does NOT change the filter.
        #
        # Parameters:
        #     lead_s: how far ahead to look, in seconds (e.g. 0.15).
        # Input: a time offset.
        # Output: (2,) predicted position (x, y) in metres.
        return (self.transition_matrix(lead_s) @ self.x)[:2]

    def predicted_path(self, horizon_s: float, n: int = 20) -> np.ndarray:
        # Sample the future arc for drawing.
        #
        # Parameters:
        #     horizon_s: how far ahead the path should reach, in seconds.
        #     n:         number of points along it.
        # Input: a horizon and a point count.
        # Output: (n, 2) array of future positions (x, y) in metres.
        return np.array([self.predict_ahead(t) for t in np.linspace(0, horizon_s, n)])


def filter_throw(throw, cfg: KalmanConfig | None = None) -> dict[str, np.ndarray]:
    # Run a fresh filter over a whole synthetic throw, frame by frame.
    #
    # Parameters:
    #     throw: a SyntheticThrow (anything with .n_frames, .dt, .measurements()).
    #     cfg:   KalmanConfig; None = defaults.
    # Input: a simulated throw.
    # Output: dict of arrays indexed by frame number:
    #         pos, vel, acc, sigma  (N, 2) each, NaN before the track starts;
    #         active                (N,) bool, True while a track exists.
    kf = KalmanFilter(cfg or KalmanConfig())
    n = throw.n_frames
    out = {k: np.full((n, 2), np.nan) for k in ("pos", "vel", "acc", "sigma")}
    out["active"] = np.zeros(n, dtype=bool)
    for i, _, z in throw.measurements():
        out["active"][i] = kf.step(throw.dt, z)
        if kf.active:
            out["pos"][i], out["vel"][i] = kf.position, kf.velocity
            out["acc"][i], out["sigma"][i] = kf.acceleration, kf.position_sigma
    return out
