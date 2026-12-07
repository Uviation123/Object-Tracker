"""R8: drawing the SIMULATED radar. OpenCV, like overlay.py, so the panels can be
stacked next to the camera view in one video or window.

Three panels (all BGR images):
  range_doppler_image   the heatmap the detector works on, with detections circled.
  RadarScreen           the classic round-sweep display: rings, sweep, fading blips, trails.
  camera_panel          the camera frame plus a line where the radar says the ball is sideways.
  compose               stacks panels left to right at one height.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from ..config import RadarConfig
from .interface import Detection
from .params import RadarParams
from .processing import speed_axis

WHITE, RED, ORANGE = (255, 255, 255), (60, 60, 230), (40, 150, 255)       # BGR
PHOSPHOR = (90, 255, 110)                                                   # radar-screen green
BG = (28, 28, 28)


def _text(img, s, org, scale=0.5, color=WHITE, thick=1):
    # Anti-aliased text at pixel position `org` (bottom-left of the text). Modifies img.
    cv2.putText(img, s, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


# ------------------------------------------------------------------ range-Doppler heatmap

def rd_to_pixel(range_m: float, speed_mps: float, rect: tuple[int, int, int, int],
                max_range_m: float, top_speed: float, bottom_speed: float) -> tuple[float, float]:
    # Where does a (range, speed) point land inside the heatmap rectangle?
    #
    # Parameters:
    #     range_m, speed_mps: the point (speed positive = approaching).
    #     rect:               (x0, y0, width, height) of the heatmap in the image, pixels.
    #     max_range_m:        range at the right edge (left edge is 0).
    #     top_speed, bottom_speed: speeds at the top and bottom edges (top is +, approaching).
    # Input: a point and the plot geometry.
    # Output: (x, y) pixel coordinates (floats).
    x0, y0, w, h = rect
    return (x0 + range_m / max_range_m * w,
            y0 + (top_speed - speed_mps) / (top_speed - bottom_speed) * h)


def range_doppler_image(power: np.ndarray, params: RadarParams, rcfg: RadarConfig,
                        detections: list[Detection], truth: tuple[float, float] | None = None,
                        size: int = 480, dynamic_range_db: float = 40.0) -> np.ndarray:
    # The range-Doppler heatmap as a square image with axes.
    #
    # Parameters:
    #     power:      (n_doppler, n_range) power map, e.g. SimulatedRadar.last_power
    #                 (clutter already removed). Row 0 is +max speed (approaching).
    #     params:     derived radar numbers (max range, speed resolution).
    #     rcfg:       radar settings (number of chirps).
    #     detections: CFAR detections to circle in red.
    #     truth:      optional (range_m, speed_mps) of the real ball, drawn as a white ring.
    #     size:       image side in pixels.  dynamic_range_db: colour scale above the noise.
    # Input: one frame's power map and its detections.
    # Output: (size, size, 3) uint8 BGR image. Colour: viridis, 0 = noise floor (median),
    #         bright = `dynamic_range_db` above it.
    db = 10.0 * np.log10(power + 1e-12)
    floor = np.median(db)
    gray = (np.clip((db - floor) / dynamic_range_db, 0.0, 1.0) * 255).astype(np.uint8)
    heat = cv2.applyColorMap(gray, cv2.COLORMAP_VIRIDIS)

    left, right, top, bottom = 56, 14, 44, 44
    w, h = size - left - right, size - top - bottom
    canvas = np.full((size, size, 3), BG, np.uint8)
    canvas[top:top + h, left:left + w] = cv2.resize(heat, (w, h), interpolation=cv2.INTER_NEAREST)
    rect = (left, top, w, h)

    dv = params.speed_resolution_mps
    speeds = speed_axis(rcfg.n_chirps, dv)
    top_speed, bottom_speed = speeds[0] + dv / 2, speeds[-1] - dv / 2
    for r in range(0, int(params.max_range_m) + 1, 2):                      # range ticks
        x, _ = rd_to_pixel(r, 0, rect, params.max_range_m, top_speed, bottom_speed)
        cv2.line(canvas, (int(x), top + h), (int(x), top + h + 5), WHITE, 1)
        _text(canvas, str(r), (x - 6, top + h + 20), 0.45)
    for v in range(-20, 21, 10):                                            # speed ticks
        _, y = rd_to_pixel(0, v, rect, params.max_range_m, top_speed, bottom_speed)
        cv2.line(canvas, (left - 5, int(y)), (left, int(y)), WHITE, 1)
        _text(canvas, f"{v:+d}" if v else "0", (6, y + 5), 0.45)
    _, y0 = rd_to_pixel(0, 0, rect, params.max_range_m, top_speed, bottom_speed)
    for x in range(left, left + w, 8):                                      # dotted zero-speed line
        cv2.line(canvas, (x, int(y0)), (x + 3, int(y0)), (200, 200, 200), 1)
    _text(canvas, "range (m)", (left + w // 2 - 30, size - 8), 0.5, (200, 200, 200))
    _text(canvas, "RANGE-DOPPLER (clutter removed)", (left, 18), 0.5)
    _text(canvas, "speed toward radar (m/s)", (4, top - 10), 0.4, (200, 200, 200))

    if truth is not None:
        x, y = rd_to_pixel(truth[0], truth[1], rect, params.max_range_m, top_speed, bottom_speed)
        cv2.circle(canvas, (int(x), int(y)), 18, WHITE, 1, cv2.LINE_AA)
    for d in detections:
        x, y = rd_to_pixel(d.range_m, d.speed_mps, rect, params.max_range_m, top_speed, bottom_speed)
        cv2.circle(canvas, (int(x), int(y)), 11, RED, 2, cv2.LINE_AA)
    return canvas


# ----------------------------------------------------------------------------- radar screen

def polar_to_screen(range_m: float, angle_deg: float, origin: tuple[float, float],
                    px_per_m: float) -> tuple[float, float]:
    # Radar-screen position of a (range, angle) point: straight up = angle 0, right = +angle.
    #
    # Parameters:
    #     range_m, angle_deg: the detection.
    #     origin:             pixel position of the radar (bottom centre of the screen).
    #     px_per_m:           pixels per metre of range.
    # Input: a polar point and the screen geometry.
    # Output: (x, y) pixels (y grows downward, so "forward" subtracts).
    a = np.radians(angle_deg)
    return origin[0] + range_m * np.sin(a) * px_per_m, origin[1] - range_m * np.cos(a) * px_per_m


class RadarScreen:
    """The classic round-sweep display (a sector, since the antennas see about +-60 degrees).

    HONESTY NOTE: the sweeping line is cosmetic. A mechanical radar sees only where its
    dish points, so its blips appear when the beam passes. Our electronic radar senses
    ALL angles in every frame, so detections are drawn as soon as a frame arrives; the
    sweep just gives the display its familiar look. Blips fade like a phosphor screen,
    and a thin line joins successive blips: the trail.
    """

    def __init__(self, max_range_m: float, size: int = 480, fov_deg: float = 120.0, fade_frames: int = 10):
        # Parameters:
        #     max_range_m: range at the outer ring.  size: image side in pixels.
        #     fov_deg:     total angular width shown.  fade_frames: frames until a blip vanishes.
        # Input: display settings.
        # Output: an empty screen (call add_frame once per radar frame, render to draw).
        self.max_range_m, self.size, self.fov_deg, self.fade = max_range_m, size, fov_deg, fade_frames
        self.origin = (size / 2.0, size - 34.0)
        self.px_per_m = (size - 70.0) / max_range_m
        self.history: deque = deque(maxlen=fade_frames)
        self._background = self._make_background()

    def _make_background(self) -> np.ndarray:
        # Static part: dark plate, range rings every 2 m, angle spokes every 30 degrees.
        img = np.full((self.size, self.size, 3), (18, 24, 18), np.uint8)
        o = (int(self.origin[0]), int(self.origin[1]))
        dim = (60, 110, 60)
        half = self.fov_deg / 2
        for r in range(2, int(self.max_range_m) + 1, 2):
            rad = int(r * self.px_per_m)
            cv2.ellipse(img, o, (rad, rad), 0, -90 - half, -90 + half, dim, 1, cv2.LINE_AA)
            _text(img, f"{r} m", (o[0] + 4, o[1] - rad + 14), 0.4, dim)
        for a in np.arange(-half, half + 1, 30):
            tip = polar_to_screen(self.max_range_m, a, self.origin, self.px_per_m)
            cv2.line(img, o, (int(tip[0]), int(tip[1])), dim, 1, cv2.LINE_AA)
            lab = polar_to_screen(self.max_range_m + 0.7, a, self.origin, self.px_per_m)
            _text(img, f"{a:+.0f}", (lab[0] - 14, lab[1] + 4), 0.4, dim)
        cv2.circle(img, o, 4, PHOSPHOR, -1, cv2.LINE_AA)
        _text(img, "RADAR SCREEN (simulated)", (10, 20), 0.5, PHOSPHOR)
        return img

    def add_frame(self, detections: list[Detection]) -> None:
        # Record one radar frame's detections (call once per radar frame, in order).
        #
        # Parameters:
        #     detections: that frame's list (may be empty).
        # Input: detections.
        # Output: nothing; older frames fade and eventually drop out.
        self.history.append(list(detections))

    def render(self, sweep_deg: float, sweep_dir: int = 1, frac: float = 0.0,
               truth: tuple[float, float] | None = None) -> np.ndarray:
        # Draw the screen: sweep wedge, fading blips, trail.
        #
        # Parameters:
        #     sweep_deg: current angle of the sweep line.
        #     sweep_dir: +1 if the sweep is moving toward +angle, -1 otherwise (the glow trails behind).
        #     frac:      how far (0..1) we are into the current radar frame; only makes fading smooth.
        #     truth:     optional (range_m, angle_deg) of the real ball, drawn as a white cross.
        # Input: sweep state and optional truth.
        # Output: (size, size, 3) uint8 BGR image.
        img = self._background.copy()
        o = (int(self.origin[0]), int(self.origin[1]))
        glow = np.zeros_like(img)
        for k in range(24):                                     # wedge trailing behind the sweep line
            a0 = sweep_deg - sweep_dir * k * 1.2
            a1 = a0 - sweep_dir * 1.2
            pts = np.array([o, polar_to_screen(self.max_range_m, a0, self.origin, self.px_per_m),
                            polar_to_screen(self.max_range_m, a1, self.origin, self.px_per_m)], np.int32)
            level = 0.55 * (1 - k / 24)
            cv2.fillConvexPoly(glow, pts, tuple(int(c * level) for c in PHOSPHOR), cv2.LINE_AA)
        img = cv2.add(img, glow)
        tip = polar_to_screen(self.max_range_m, sweep_deg, self.origin, self.px_per_m)
        cv2.line(img, o, (int(tip[0]), int(tip[1])), PHOSPHOR, 2, cv2.LINE_AA)

        n = len(self.history)
        prev = None
        for j, dets in enumerate(self.history):                 # oldest first
            age = (n - 1 - j) + frac
            level = max(0.0, 1.0 - age / self.fade)
            if not dets or level <= 0:
                continue
            best = max(dets, key=lambda d: d.snr_db)
            p = polar_to_screen(best.range_m, best.angle_deg, self.origin, self.px_per_m)
            if prev is not None:                                # trail: line from the previous blip
                cv2.line(img, (int(prev[0]), int(prev[1])), (int(p[0]), int(p[1])),
                         tuple(int(c * level) for c in PHOSPHOR), 1, cv2.LINE_AA)
            prev = p
            for d in dets:
                q = polar_to_screen(d.range_m, d.angle_deg, self.origin, self.px_per_m)
                cv2.circle(img, (int(q[0]), int(q[1])), int(2 + 4 * level),
                           tuple(int(c * level) for c in PHOSPHOR), -1, cv2.LINE_AA)
        if self.history and self.history[-1]:                   # label the newest detection
            d = max(self.history[-1], key=lambda d: d.snr_db)
            q = polar_to_screen(d.range_m, d.angle_deg, self.origin, self.px_per_m)
            _text(img, f"{d.range_m:.1f} m  {d.speed_mps:+.1f} m/s  {d.angle_deg:+.0f} deg",
                  (min(q[0] + 10, self.size - 190), q[1] - 8), 0.42, PHOSPHOR)
        if truth is not None:
            t = polar_to_screen(truth[0], truth[1], self.origin, self.px_per_m)
            cv2.drawMarker(img, (int(t[0]), int(t[1])), WHITE, cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
        return img


def sweep_angle(frame_index: float, fov_deg: float = 120.0, period_frames: float = 8.0) -> tuple[float, int]:
    # Cosmetic sweep: a triangle wave across the field of view.
    #
    # Parameters:
    #     frame_index:   time in radar frames (fractions allowed).
    #     fov_deg:       total width swept.  period_frames: frames for one back-and-forth.
    # Input: a time.
    # Output: (angle in degrees, direction +1 or -1).
    phase = (frame_index / period_frames) % 1.0
    tri = 4 * phase - 1 if phase < 0.5 else 3 - 4 * phase       # -1 (left edge) -> +1 -> back to -1
    return float(tri * fov_deg / 2), (1 if phase < 0.5 else -1)


# ------------------------------------------------------------------------ camera + layout

def camera_panel(frame: np.ndarray, ball_px: tuple[float, float] | None, radar_x_px: float | None,
                 height: int = 480) -> np.ndarray:
    # The camera view with the radar's knowledge overlaid.
    #
    # Parameters:
    #     frame:      (h, w, 3) BGR camera image.
    #     ball_px:    the ball's true pixel position (white ring), or None.
    #     radar_x_px: pixel column where the radar says the ball is sideways, or None.
    #                 Drawn as a vertical line: the radar knows x but NOT height.
    #     height:     output height in pixels (width keeps the aspect ratio).
    # Input: a frame and the overlay positions (in the frame's own pixel coordinates).
    # Output: a new BGR image scaled to `height`; the input is untouched.
    out = frame.copy()
    if radar_x_px is not None:
        u = int(round(radar_x_px))
        cv2.line(out, (u, 0), (u, out.shape[0]), ORANGE, 2, cv2.LINE_AA)
    if ball_px is not None:
        cv2.circle(out, (int(ball_px[0]), int(ball_px[1])), 22, WHITE, 2, cv2.LINE_AA)
    scale = height / out.shape[0]
    out = cv2.resize(out, (int(round(out.shape[1] * scale)), height), interpolation=cv2.INTER_AREA)
    _text(out, "CAMERA", (12, 26), 0.7)
    if radar_x_px is not None:
        _text(out, "orange line: radar x (height unknown)", (12, height - 14), 0.5, ORANGE)
    return out


def compose(panels: list[np.ndarray], height: int = 480) -> np.ndarray:
    # Stack panels left to right at a common height, with a thin white divider.
    #
    # Parameters:
    #     panels: BGR images (any size).  height: output height in pixels.
    # Input: the panels.
    # Output: one BGR image of height `height`.
    resized = []
    for p in panels:
        if p.shape[0] != height:
            p = cv2.resize(p, (int(round(p.shape[1] * height / p.shape[0])), height), interpolation=cv2.INTER_AREA)
        resized.append(p)
        resized.append(np.full((height, 2, 3), 255, np.uint8))
    return np.hstack(resized[:-1])
