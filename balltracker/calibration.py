"""Pixel <-> metre conversion (the yardstick click tool is added in stage 7).

Two coordinate systems are in play:

  image (pixels)          world (metres)
  (0,0)───► u             y ▲
    │                       │
    ▼ v                     └───► x
                          (0,0) = bottom-left of the frame

Images put the origin top-left with v growing DOWN. Physics is nicer with y
growing UP, because then gravity is simply ay ≈ -9.81 m/s². So every conversion
flips v. Keeping that flip in ONE place (this class) avoids sign bugs
scattered around the code.

Assumption: the ball moves in a plane roughly parallel to the camera sensor
(you throw across the view, not towards the camera) at the same distance as
the yardstick. Then one scale factor (px per metre) is valid everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PixelScale:
    # Fields (the constructor arguments):
    #   px_per_m:        scale factor, how many pixels equal one metre.
    #   image_height_px: frame height in pixels, needed to flip the v axis.
    px_per_m: float
    image_height_px: int

    def to_world(self, px: np.ndarray) -> np.ndarray:
        # (..., 2) pixel coords (u, v) -> (..., 2) metres (x, y), y up.
        #
        # Parameters:
        #     px: pixel coordinates; last axis is (u, v), v measured downward
        #         from the top of the image.
        # Input: one point (2,) or many points (N, 2) in pixels.
        # Output: same shape, in metres (x, y), with y measured upward.
        px = np.asarray(px, dtype=float)
        x = px[..., 0] / self.px_per_m
        y = (self.image_height_px - px[..., 1]) / self.px_per_m
        return np.stack([x, y], axis=-1)

    def to_pixels(self, xy: np.ndarray) -> np.ndarray:
        # (..., 2) metres (x, y) -> (..., 2) pixel coords (u, v).
        #
        # Parameters:
        #     xy: world coordinates in metres; last axis is (x, y), y measured
        #         upward from the bottom of the frame.
        # Input: one point (2,) or many points (N, 2) in metres.
        # Output: same shape, in pixels (u, v), with v measured downward.
        xy = np.asarray(xy, dtype=float)
        u = xy[..., 0] * self.px_per_m
        v = self.image_height_px - xy[..., 1] * self.px_per_m
        return np.stack([u, v], axis=-1)

    def m_to_px(self, metres: float) -> float:
        # Convert a length (not a position) from metres to pixels.
        #
        # Parameters:
        #     metres: the length in metres.
        # Input: a single distance in metres (no axis flip, it's not a position).
        # Output: the same distance in pixels (float).
        return metres * self.px_per_m

    def px_to_m(self, pixels: float) -> float:
        # Convert a length (not a position) from pixels to metres.
        #
        # Parameters:
        #     pixels: the length in pixels.
        # Input: a single distance in pixels (no axis flip, it's not a position).
        # Output: the same distance in metres (float).
        return pixels / self.px_per_m


# ------------------------------------------------------------------ calibration files
#
# No yardstick? Any object of KNOWN length works, as long as it lies in the same
# plane the ball flies through. A few common ones (centimetres):
#   US Letter paper  21.59 (short edge)  27.94 (long edge)
#   A4 paper         21.0  (short edge)  29.7  (long edge)
#   credit card       8.56 (long edge)    5.40 (short edge)
#   standard door    203 (height)
# Or use the ball itself if you know its diameter (tennis ball 6.7 cm).

import json
import math
from pathlib import Path


def scale_from_points(p1: tuple[float, float], p2: tuple[float, float], length_m: float) -> float:
    # Pixels per metre from two clicked points that are `length_m` apart in the scene.
    #
    # Parameters:
    #     p1, p2:   the two points in pixels (u, v).
    #     length_m: the real distance between them in metres (> 0).
    # Input: two pixel positions and the real length between them.
    # Output: px_per_m as a float. Raises ValueError if the points coincide or
    #         the length isn't positive.
    if length_m <= 0:
        raise ValueError("length_m must be positive")
    d = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    if d < 1e-6:
        raise ValueError("the two points are the same")
    return d / length_m


def scale_from_ball(radii_px: list[float], diameter_m: float) -> float:
    # Pixels per metre from the ball's own size.
    #
    # Uses the MEDIAN detected radius, so a few badly-blurred frames don't matter.
    # Less accurate than a ruler (a one-pixel radius error is several percent
    # for a small ball), but needs no reference object.
    #
    # Parameters:
    #     radii_px:   detected ball radii in pixels, one per detection.
    #     diameter_m: the ball's real diameter in metres (> 0).
    # Input: radius measurements and the known diameter.
    # Output: px_per_m as a float. Raises ValueError if there are no radii.
    if not radii_px:
        raise ValueError("no ball detections to measure")
    if diameter_m <= 0:
        raise ValueError("diameter_m must be positive")
    radii = sorted(radii_px)
    median_r = radii[len(radii) // 2] if len(radii) % 2 else (radii[len(radii) // 2 - 1] + radii[len(radii) // 2]) / 2
    return 2.0 * median_r / diameter_m


def calibration_path(video_path: str, folder: str = "data/labels") -> Path:
    # Where a video's calibration file lives: <folder>/<video name>_calibration.json.
    #
    # Parameters:
    #     video_path: path to the video.
    #     folder:     directory for label/calibration files.
    # Input: a video path.
    # Output: the Path of its calibration file (may not exist yet).
    return Path(folder) / f"{Path(video_path).stem}_calibration.json"


def save_calibration(path: str | Path, px_per_m: float, method: str, **details) -> None:
    # Write a calibration file (small JSON, safe to commit unlike the video).
    #
    # Parameters:
    #     path:      output file; parent folders are created.
    #     px_per_m:  the scale.
    #     method:    how it was obtained, e.g. "points" or "ball".
    #     **details: anything worth keeping (points, reference length, ...).
    # Input: a path, the scale and notes.
    # Output: nothing; writes the file.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"px_per_m": px_per_m, "method": method, **details}, indent=2),
                    encoding="utf-8")


def load_calibration(path: str | Path) -> float | None:
    # Read the scale from a calibration file.
    #
    # Parameters:
    #     path: the calibration JSON.
    # Input: a file path.
    # Output: px_per_m as a float, or None if the file doesn't exist.
    #         Raises ValueError if it exists but has no usable scale.
    path = Path(path)
    if not path.exists():
        return None
    value = json.loads(path.read_text(encoding="utf-8")).get("px_per_m")
    if not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{path} has no valid px_per_m")
    return float(value)
