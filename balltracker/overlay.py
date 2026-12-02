"""Drawing on video frames. Stage 4 adds the gimbal crosshair; stage 8 adds the
trail, predicted arc and the side-by-side chase | predict layout."""

from __future__ import annotations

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


def draw_aim_view(frame: np.ndarray, aims: dict[str, tuple[float, float]],
                  ball_px: tuple[float, float] | None, errors: dict[str, float | None],
                  hits: dict[str, bool], trails: dict[str, list[tuple[float, float]]]) -> np.ndarray:
    # Draw both aiming modes' crosshairs on one frame so they can be compared.
    #
    # Parameters:
    #     frame:   (h, w, 3) uint8 BGR image.
    #     aims:    {mode: (u, v)} pixel where each gimbal points.
    #     ball_px: the ball's (u, v) in pixels, or None if unknown this frame.
    #     errors:  {mode: angular error in degrees, or None if the ball is unknown}.
    #     hits:    {mode: True if that gimbal is on target}.
    #     trails:  {mode: recent aim points, oldest first}.
    # Input: a frame plus both gimbals' state for that frame.
    # Output: a new annotated BGR image; the input is untouched.
    out = frame.copy()
    for mode, pts in trails.items():
        for i in range(1, len(pts)):
            cv2.line(out, (int(pts[i - 1][0]), int(pts[i - 1][1])), (int(pts[i][0]), int(pts[i][1])),
                     MODE_COLORS[mode], 1 + i * 2 // len(pts), cv2.LINE_AA)
    if ball_px is not None:
        cv2.circle(out, (int(round(ball_px[0])), int(round(ball_px[1]))), 5, WHITE, 1, cv2.LINE_AA)
    for k, (mode, (u, v)) in enumerate(aims.items()):
        c = MODE_COLORS[mode]
        a = (int(round(u)), int(round(v)))
        r = 30 - 8 * k                                               # different sizes: easy to tell apart
        cv2.circle(out, a, r, c, 3 if hits.get(mode) else 2, cv2.LINE_AA)
        cv2.line(out, (a[0] - r - 12, a[1]), (a[0] + r + 12, a[1]), c, 1, cv2.LINE_AA)
        cv2.line(out, (a[0], a[1] - r - 12), (a[0], a[1] + r + 12), c, 1, cv2.LINE_AA)
        e = errors.get(mode)
        text = f"{mode:<8} " + ("ball not seen" if e is None else f"error {e:4.1f} deg"
                                + ("  ON TARGET" if hits.get(mode) else ""))
        cv2.putText(out, text, (14, 34 + 34 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 2, cv2.LINE_AA)
    return out
