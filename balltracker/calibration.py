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
