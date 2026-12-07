"""Stage 8: the frame loop that wires the stages together.

    frames (detection already done) -> Kalman filter -> chase + predict gimbals -> log

The loop knows nothing about where frames come from (fake throw, video file,
later a webcam) or what is drawn: a source yields frames, and an optional
callback receives each frame's result. That keeps it testable without any
video, and lets every command share one loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

from .aiming import MODES, DualAimer
from .calibration import PixelScale
from .config import Config
from .gimbal import CameraModel, angle_distance_deg
from .metrics import FrameTimer


@dataclass
class FrameResult:
    """Everything known after processing one frame."""
    t: float
    ball_px: tuple[float, float] | None            # the ball's position, None if unknown
    aims_px: dict[str, tuple[float, float]]        # where each gimbal points (empty: no track)
    errors: dict[str, float | None]                # angle gimbal-to-ball per mode, degrees
    hits: dict[str, bool]
    path_px: np.ndarray | None                     # (n, 2) predicted arc, None: no track


def run_pipeline(cfg: Config, frames: Iterable, width: int, height: int, fps: float, scale: PixelScale,
                 timer: FrameTimer | None = None, time_source: bool = True,
                 on_frame: Callable[[np.ndarray, FrameResult], None] | None = None) -> tuple[dict, float]:
    # Run the tracker over every frame.
    #
    # Parameters:
    #     cfg:           full Config.
    #     frames:        yields (frame, z, ball_px, ball_radius_px); z = detection
    #                    in metres or None. A live source adds a 5th item, the
    #                    frame's timestamp in seconds, which then sets t and dt.
    #     width, height: frame size in pixels.
    #     fps:           frame rate; dt = 1 / fps.
    #     scale:         metres <-> pixels.
    #     timer:         measures processing time per frame, if given.
    #     time_source:   True = fetching a frame is real work (decode + detect)
    #                    and is timed; False for fake throws.
    #     on_frame:      called with (frame, FrameResult) for drawing.
    # Input: a stream of frames with detections.
    # Output: (log, lead_s). log is a dict of arrays, one row per frame (NaN =
    #         unknown): t, ball, chase, predict (N, 2 angles), err_chase,
    #         err_predict, radius (deg), truth_m, pred_m, hold_m, acc (N, 2).
    cam = CameraModel.from_config(cfg.gimbal, width, height)
    aimer = DualAimer(cfg.kalman, cfg.gimbal, cfg.aiming, cam, scale)
    timer = timer or FrameTimer()
    dt = 1.0 / fps
    horizon_s = cfg.metrics.prediction_horizon_ms / 1000.0
    nan2 = (np.nan, np.nan)
    keys = ("t", "ball", *MODES, *(f"err_{m}" for m in MODES), "radius", "truth_m", "pred_m", "hold_m", "acc")
    rows: dict[str, list] = {k: [] for k in keys}

    source = iter(frames)
    i = 0
    previous_t = 0.0
    while True:
        if time_source:
            timer.start()
        item = next(source, None)
        if item is None:
            break
        frame, z, ball_px, ball_r_px, *stamp = item
        if not time_source:
            timer.start()
        t = stamp[0] if stamp else i * dt
        step_dt = t - previous_t if stamp and i else dt
        previous_t = t
        angles = aimer.step(t, step_dt, z)
        timer.stop()

        ball = cam.pixel_to_angles(*ball_px) if ball_px else None
        radius = cam.angular_radius_deg(ball_r_px) if ball_px else np.nan
        errors = {m: angle_distance_deg(ball, angles[m]) if angles and ball else None for m in MODES}
        hits = {m: errors[m] is not None and errors[m] <= radius for m in MODES}

        rows["t"].append(t)
        rows["ball"].append(ball or nan2)
        rows["radius"].append(radius)
        rows["truth_m"].append(scale.to_world(np.array(ball_px)) if ball_px else nan2)
        rows["pred_m"].append(aimer.kf.predict_ahead(horizon_s) if angles else nan2)
        rows["hold_m"].append(aimer.kf.position if angles else nan2)
        rows["acc"].append(aimer.kf.acceleration if angles else nan2)
        for m in MODES:
            rows[m].append(angles[m] if angles else nan2)
            rows[f"err_{m}"].append(np.nan if errors[m] is None else errors[m])

        if on_frame:
            aims = {m: cam.angles_to_pixel(*angles[m]) for m in MODES} if angles else {}
            path = scale.to_pixels(aimer.kf.predicted_path(cfg.overlay.predicted_path_s)) if angles else None
            on_frame(frame, FrameResult(t, ball_px, aims, errors, hits, path))
        i += 1

    return {k: np.array(v, dtype=float) for k, v in rows.items()}, aimer.lead_s
