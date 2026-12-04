"""Drawing on video frames. Stage 4 adds the gimbal crosshair; stage 8 adds the
trail, predicted arc and the side-by-side chase | predict layout."""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

RED, GREEN, WHITE = (60, 60, 230), (60, 200, 60), (255, 255, 255)   # BGR


def draw_gimbal_view(frame: np.ndarray, aim_px: tuple[float, float], ball_px: tuple[float, float],
                     error_deg: float, hit: bool, trail: list[tuple[float, float]] | None = None,
                     label: str = "") -> np.ndarray:
    # Draw the gimbal's aim point, the ball's true position and the gap between them.
    #
    # Parameters:
    #     frame:     (h, w, 3) uint8 BGR image.
    #     aim_px:    where the gimbal is pointing, in pixels (u, v).
    #     ball_px:   the ball's true position, in pixels (u, v).
    #     error_deg: angle between aim and ball, shown as text.
    #     hit:       True if the aim is within the ball's angular radius.
    #     trail:     recent aim points (oldest first) drawn as a fading line, or None.
    #     label:     text shown top-left, e.g. "chase".
    # Input: a frame and the gimbal / ball positions for that frame.
    # Output: a new annotated BGR image; the input is untouched.
    out = frame.copy()
    color = GREEN if hit else RED
    a = (int(round(aim_px[0])), int(round(aim_px[1])))
    b = (int(round(ball_px[0])), int(round(ball_px[1])))

    if trail:
        for i in range(1, len(trail)):
            p, q = trail[i - 1], trail[i]
            cv2.line(out, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), color,
                     1 + i * 2 // len(trail), cv2.LINE_AA)

    cv2.line(out, a, b, WHITE, 1, cv2.LINE_AA)                            # the miss distance
    cv2.circle(out, a, 28, color, 2, cv2.LINE_AA)                          # crosshair
    cv2.line(out, (a[0] - 40, a[1]), (a[0] + 40, a[1]), color, 1, cv2.LINE_AA)
    cv2.line(out, (a[0], a[1] - 40), (a[0], a[1] + 40), color, 1, cv2.LINE_AA)

    status = "ON TARGET" if hit else "off target"
    cv2.putText(out, f"{label}  error {error_deg:.1f} deg  {status}".strip(), (14, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    return out


# Fixed colour per aiming mode (BGR), used in every video.
MODE_COLORS = {"chase": (60, 60, 230), "predict": (230, 150, 30)}      # red, blue


def _point(p) -> tuple[int, int]:
    # Pixel as ints, limited so a wild extrapolation can't overflow OpenCV.
    return tuple(int(round(min(max(float(c), -10000.0), 10000.0))) for c in p)


def draw_panel(frame: np.ndarray, mode: str, result, trail: list[tuple[float, float]]) -> np.ndarray:
    # One half of the comparison: ball trail, predicted arc and one gimbal's crosshair.
    #
    # Parameters:
    #     frame:  (h, w, 3) uint8 BGR image.
    #     mode:   "chase" or "predict".
    #     result: the pipeline's FrameResult for this frame.
    #     trail:  recent ball positions in pixels, oldest first.
    # Input: a frame and its tracking result.
    # Output: a new annotated image; the input is untouched.
    out = frame.copy()
    color = MODE_COLORS[mode]
    for i in range(1, len(trail)):
        cv2.line(out, _point(trail[i - 1]), _point(trail[i]), WHITE, 1 + i * 2 // len(trail), cv2.LINE_AA)
    if result.path_px is not None:
        for p in result.path_px[1:]:                              # dotted = not happened yet
            cv2.circle(out, _point(p), 2, GREEN, -1, cv2.LINE_AA)
    if result.ball_px is not None:
        cv2.circle(out, _point(result.ball_px), 5, WHITE, 1, cv2.LINE_AA)
    if mode in result.aims_px:
        a = _point(result.aims_px[mode])
        cv2.circle(out, a, 24, color, 3 if result.hits[mode] else 2, cv2.LINE_AA)
        cv2.line(out, (a[0] - 36, a[1]), (a[0] + 36, a[1]), color, 1, cv2.LINE_AA)
        cv2.line(out, (a[0], a[1] - 36), (a[0], a[1] + 36), color, 1, cv2.LINE_AA)
    error = result.errors.get(mode)
    text = mode.upper() + ("" if error is None else f"  error {error:.1f} deg"
                           + ("  ON TARGET" if result.hits[mode] else ""))
    cv2.putText(out, text, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return out


class SideBySide:
    """Builds the chase | predict frames, remembering the ball's recent positions."""

    def __init__(self, trail_length: int):
        # Input: how many past positions to keep. Output: an empty trail.
        self.trail: deque = deque(maxlen=trail_length)

    def draw(self, frame: np.ndarray, result) -> np.ndarray:
        # Input: a frame and its FrameResult.
        # Output: an image twice as wide: chase on the left, predict on the right.
        if result.ball_px is not None:
            self.trail.append(result.ball_px)
        out = np.hstack([draw_panel(frame, m, result, list(self.trail)) for m in MODE_COLORS])
        cv2.line(out, (frame.shape[1], 0), (frame.shape[1], frame.shape[0]), WHITE, 2)
        return out
