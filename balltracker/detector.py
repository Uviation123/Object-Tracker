"""Stage 2: find the ball in a single video frame.

Pipeline for one frame (BGR image in, Detection or None out):

    1. COLOUR MASK   BGR -> HSV, keep pixels inside the ball's HSV range.
                     HSV is used instead of RGB because "orange" is one narrow
                     band of hue, whether the ball is in sun or shade.
    2. CLEAN UP      morphological opening removes speckle, closing fills
                     holes (e.g. the shiny highlight on the ball).
    3. SHAPE FILTER  each blob must have a plausible radius and be round
                     (circularity). This rejects an orange sofa or a hand.
    4. FALLBACK      if no colour blob qualifies, look for any *moving* round
                     blob using background subtraction (MOG2). Weaker, but it
                     works for a ball whose colour we haven't tuned.

The detector returns the blob's centroid in PIXELS. Converting to metres is
the calibration step's job, and filtering the noise is the Kalman filter's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import DetectionConfig


@dataclass(frozen=True)
class Detection:
    # One ball sighting in one frame.
    u: float            # centroid x in pixels (0 = left edge)
    v: float            # centroid y in pixels (0 = TOP edge, image convention)
    radius_px: float    # radius of a circle with the same area as the blob
    circularity: float  # 1.0 = perfect circle
    method: str         # "color" or "background"


class BallDetector:
    def __init__(self, cfg: DetectionConfig):
        # Parameters:
        #     cfg: detection settings (HSV ranges, size limits, circularity...).
        # Input: a DetectionConfig.
        # Output: a ready detector. Keep ONE detector per video: the
        #         background model inside it learns across frames.
        self.cfg = cfg
        k = max(1, int(cfg.morph_kernel_px))
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=cfg.bg_history, varThreshold=cfg.bg_var_threshold, detectShadows=False)

    # ------------------------------------------------------------------ masks

    def color_mask(self, frame: np.ndarray) -> np.ndarray:
        # Binary mask of pixels inside the ball's HSV range (before clean-up).
        #
        # Parameters:
        #     frame: (h, w, 3) uint8 BGR image.
        # Input: one video frame.
        # Output: (h, w) uint8 mask, 255 = ball-coloured, 0 = not.
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(self.cfg.hsv_lower), np.array(self.cfg.hsv_upper))
        if self.cfg.hsv_lower2 is not None and self.cfg.hsv_upper2 is not None:
            # Red sits at both ends of the hue axis (H~0 and H~179), so it
            # needs two ranges OR-ed together.
            mask |= cv2.inRange(hsv, np.array(self.cfg.hsv_lower2), np.array(self.cfg.hsv_upper2))
        return mask

    def _clean(self, mask: np.ndarray) -> np.ndarray:
        # Remove speckle (open), then fill small holes (close).
        #
        # Parameters:
        #     mask: (h, w) uint8 binary mask.
        # Input: a raw mask.
        # Output: the cleaned mask, same shape.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)

    # --------------------------------------------------------------- blobs

    def _best_blob(self, mask: np.ndarray, method: str) -> Detection | None:
        # Pick the most ball-like blob in a cleaned mask, or None.
        #
        # Each contour must pass the radius limits and the circularity test.
        # Among those, the winner has the highest area * circularity, so a big
        # round blob beats a small one and a round one beats a ragged one.
        #
        # Parameters:
        #     mask:   (h, w) uint8 cleaned binary mask.
        #     method: label stored in the result ("color" or "background").
        # Input: a mask and a label.
        # Output: the best Detection, or None if no blob qualifies.
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best, best_score = None, 0.0
        for c in contours:
            area = cv2.contourArea(c)
            if area <= 0:
                continue
            radius = math.sqrt(area / math.pi)
            if not (self.cfg.min_radius_px <= radius <= self.cfg.max_radius_px):
                continue
            perimeter = cv2.arcLength(c, True)
            circularity = 4 * math.pi * area / (perimeter * perimeter) if perimeter > 0 else 0.0
            if circularity < self.cfg.min_circularity:
                continue
            score = area * circularity
            if score > best_score:
                m = cv2.moments(c)
                best = Detection(m["m10"] / m["m00"], m["m01"] / m["m00"], radius, circularity, method)
                best_score = score
        return best

    # --------------------------------------------------------------- public

    def detect(self, frame: np.ndarray) -> Detection | None:
        # Find the ball in one frame.
        #
        # Call this on EVERY frame in order, even when you don't need the
        # fallback: the background model learns from each frame it sees.
        #
        # Parameters:
        #     frame: (h, w, 3) uint8 BGR image.
        # Input: the next video frame.
        # Output: a Detection, or None if the ball wasn't found.
        fg = None
        if self.cfg.use_bg_subtraction_fallback:
            fg = self._bg.apply(frame)

        found = self._best_blob(self._clean(self.color_mask(frame)), "color")
        if found is not None or fg is None:
            return found
        return self._best_blob(self._clean(fg), "background")


def draw_detection(frame: np.ndarray, det: Detection | None) -> np.ndarray:
    # Draw the detection on a COPY of the frame (green = colour, magenta = fallback).
    #
    # Parameters:
    #     frame: (h, w, 3) uint8 BGR image.
    #     det:   the Detection to draw, or None for "not found".
    # Input: a frame and its detection result.
    # Output: a new annotated BGR image; the input is untouched.
    out = frame.copy()
    if det is None:
        cv2.putText(out, "no ball", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        return out
    color = (0, 255, 0) if det.method == "color" else (255, 0, 255)
    centre = (int(round(det.u)), int(round(det.v)))
    cv2.circle(out, centre, int(round(det.radius_px)) + 3, color, 2, cv2.LINE_AA)
    cv2.drawMarker(out, centre, color, cv2.MARKER_CROSS, 10, 1)
    cv2.putText(out, f"{det.method} r={det.radius_px:.0f}px", (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    return out
