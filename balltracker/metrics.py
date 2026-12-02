"""Stage 6: numbers that say how well the tracker works.

Three questions, three metrics:

    HIT RATE            how often does the gimbal point AT the ball?
                        (angle between gimbal and ball <= the ball's own
                        angular radius, i.e. the crosshair is on the ball)
    PREDICTION ERROR    how good is the filter's forecast? A prediction made at
                        time t for time t+h is compared with where the ball
                        really was at t+h, in centimetres. Reported next to a
                        "hold" baseline (just say the ball stays where it is),
                        so you can see what the filter adds.
    PROCESSING SPEED    frames per second the pipeline can sustain. Real-time
                        use needs this to be at least the camera's fps.

All functions take plain numpy arrays, so they work on synthetic throws and on
real video alike.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class AimStats:
    n: int               # frames where both the ball and the gimbal were known
    hit_rate: float      # fraction of those frames that were on target (0..1)
    mean_deg: float      # mean angle between gimbal and ball
    median_deg: float
    worst_deg: float


def aim_stats(err_deg: np.ndarray, radius_deg: np.ndarray | float) -> AimStats:
    # Summarise how well a gimbal followed the ball.
    #
    # Parameters:
    #     err_deg:    (N,) angle between gimbal and ball per frame, in degrees.
    #                 NaN = unknown (ball not seen / no track yet): those frames
    #                 are left out rather than counted as hits or misses.
    #     radius_deg: the ball's angular radius, either one number or (N,) per frame.
    #                 A frame is a hit when err_deg <= radius_deg.
    # Input: per-frame errors and the hit threshold.
    # Output: an AimStats (all NaN and n = 0 if no frame had both).
    err = np.asarray(err_deg, dtype=float)
    rad = np.broadcast_to(np.asarray(radius_deg, dtype=float), err.shape)
    ok = ~np.isnan(err) & ~np.isnan(rad)
    if not ok.any():
        return AimStats(0, float("nan"), float("nan"), float("nan"), float("nan"))
    e = err[ok]
    return AimStats(int(ok.sum()), float(np.mean(e <= rad[ok])), float(e.mean()),
                    float(np.median(e)), float(e.max()))


def horizon_frames(horizon_s: float, fps: float) -> int:
    # How many frames ahead a time horizon is (at least 1).
    #
    # Parameters:
    #     horizon_s: look-ahead in seconds (e.g. 0.15).
    #     fps:       frames per second of the video.
    # Input: a horizon and a frame rate.
    # Output: the horizon in frames as an int, rounded, minimum 1.
    return max(1, int(round(horizon_s * fps)))


def prediction_error_cm(pred_m: np.ndarray, truth_m: np.ndarray, shift: int) -> np.ndarray:
    # Error of predictions made `shift` frames earlier, in centimetres.
    #
    # Entry i compares the prediction MADE at frame i (about frame i + shift)
    # with the truth AT frame i + shift. Frames where either is unknown (NaN),
    # or where i + shift runs past the end, are NaN.
    #
    # Parameters:
    #     pred_m:  (N, 2) position predicted at each frame for `shift` frames
    #              later, in metres; NaN where the filter had no track.
    #     truth_m: (N, 2) the ball's true position at each frame, in metres;
    #              NaN where unknown.
    #     shift:   horizon in frames (see horizon_frames), >= 0.
    # Input: predictions, truths and the horizon.
    # Output: (N,) errors in centimetres (NaN where not computable).
    pred = np.asarray(pred_m, dtype=float)
    truth = np.asarray(truth_m, dtype=float)
    n = len(pred)
    err = np.full(n, np.nan)
    if shift < n:
        err[: n - shift] = np.linalg.norm(pred[: n - shift] - truth[shift:], axis=1) * 100.0
    return err


@dataclass(frozen=True)
class ErrorStats:
    n: int
    mean: float
    median: float
    p95: float           # 95% of predictions were at least this good


def error_stats(errors: np.ndarray) -> ErrorStats:
    # Summarise an array of errors, ignoring NaNs.
    #
    # Parameters:
    #     errors: (N,) errors in any unit; NaN = unknown.
    # Input: per-frame errors.
    # Output: an ErrorStats (all NaN and n = 0 if there was nothing to summarise).
    e = np.asarray(errors, dtype=float)
    e = e[~np.isnan(e)]
    if len(e) == 0:
        return ErrorStats(0, float("nan"), float("nan"), float("nan"))
    return ErrorStats(len(e), float(e.mean()), float(np.median(e)), float(np.percentile(e, 95)))


class FrameTimer:
    """Measures how long the pipeline takes per frame.

    Call start() before the work for a frame and stop() right after it.
    Anything outside that window (drawing, writing the output video) is not
    counted, so the number reflects the tracker itself."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        # Parameters:
        #     clock: function returning seconds; replace it in tests for
        #            deterministic timing. Default: time.perf_counter.
        # Input: an optional clock function.
        # Output: a timer with no frames recorded.
        self._clock = clock
        self._t0: float | None = None
        self.total_s = 0.0
        self.frames = 0

    def start(self) -> None:
        # Mark the start of one frame's work.
        self._t0 = self._clock()

    def stop(self) -> None:
        # Mark its end and add it to the totals.
        if self._t0 is None:
            raise RuntimeError("stop() called before start()")
        self.total_s += self._clock() - self._t0
        self.frames += 1
        self._t0 = None

    @property
    def fps(self) -> float:
        # Frames per second the pipeline could sustain (NaN before any frame).
        return self.frames / self.total_s if self.total_s > 0 else float("nan")

    @property
    def mean_ms(self) -> float:
        # Average milliseconds of work per frame (NaN before any frame).
        return 1000.0 * self.total_s / self.frames if self.frames else float("nan")
