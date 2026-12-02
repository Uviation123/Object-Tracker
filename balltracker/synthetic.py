"""Fake thrown-ball generator, used to test everything without real footage.

It produces two things:
  1. `generate_throw()`: the TRUE path (position/velocity/acceleration per
     frame) plus what a detector would report: noisy positions with some
     frames missing. Because we know the truth, tests can measure exactly how
     good the Kalman filter and gimbal are.
  2. `render_frames()`: video frames of that throw (an orange ball over a
     sky/grass background with a yardstick), so the detector can be tested too.

Physics: we integrate  a = (0, -g) - k|v|v  (gravity + quadratic air drag)
with RK4 (4th-order Runge-Kutta). Why RK4 instead of the closed-form parabola?
Drag has no simple closed form, and RK4 is exact for the no-drag case anyway,
so one code path covers both.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import PixelScale
from .config import SyntheticConfig, YARDSTICK_LENGTH_M


@dataclass
class SyntheticThrow:
    """One simulated throw. Arrays are indexed by frame number."""
    fps: float
    t: np.ndarray            # (N,)   seconds since first frame
    true_pos: np.ndarray     # (N, 2) metres, world coords (y up)
    true_vel: np.ndarray     # (N, 2) m/s
    true_acc: np.ndarray     # (N, 2) m/s^2
    meas: np.ndarray         # (N, 2) noisy detections; NaN where missed
    detected: np.ndarray     # (N,)   bool, False = detector found nothing
    in_frame: np.ndarray     # (N,)   bool, ball centre inside the image
    scale: PixelScale
    ball_radius_m: float
    frame_size_px: tuple[int, int]   # (width, height)

    @property
    def dt(self) -> float:
        # Time between frames.
        #
        # Parameters: none (uses self.fps).
        # Input: nothing.
        # Output: seconds per frame (1 / fps).
        return 1.0 / self.fps

    @property
    def n_frames(self) -> int:
        # Number of frames in the throw.
        #
        # Parameters: none (uses self.t).
        # Input: nothing.
        # Output: frame count as an int.
        return len(self.t)

    def measurements(self) -> Iterator[tuple[int, float, np.ndarray | None]]:
        # Yield (frame_index, time, position-or-None), exactly like the real
        # detector stage will, so tests can feed either source into the filter.
        #
        # Parameters: none (uses the throw's own arrays).
        # Input: nothing.
        # Output: yields tuples (frame number, seconds since first frame,
        #         copy of the (x, y) measurement in metres, or None if missed).
        for i in range(self.n_frames):
            yield i, float(self.t[i]), (self.meas[i].copy() if self.detected[i] else None)


# --------------------------------------------------------------------------- physics

def _derivative(state: np.ndarray, g: float, k: float) -> np.ndarray:
    # state = [x, y, vx, vy]  ->  d(state)/dt = [vx, vy, ax, ay].
    #
    # Parameters:
    #     state: (4,) array [x, y, vx, vy] in m and m/s.
    #     g:     gravity in m/s^2 (positive number; applied downward).
    #     k:     drag coefficient in 1/m (a_drag = -k * |v| * v). 0 = no drag.
    # Input: the ball's current position and velocity plus physics constants.
    # Output: (4,) array [vx, vy, ax, ay], the rate of change of the state.
    v = state[2:]
    acc = np.array([0.0, -g]) - k * np.hypot(v[0], v[1]) * v
    return np.concatenate([v, acc])


def _rk4_step(state: np.ndarray, dt: float, g: float, k: float) -> np.ndarray:
    # Advance the state by one time step using 4th-order Runge-Kutta.
    #
    # Parameters:
    #     state: (4,) array [x, y, vx, vy] at the current time.
    #     dt:    step length in seconds (1 / fps).
    #     g:     gravity in m/s^2.
    #     k:     drag coefficient in 1/m.
    # Input: the current state and the step size.
    # Output: the (4,) state one `dt` later.
    k1 = _derivative(state, g, k)
    k2 = _derivative(state + 0.5 * dt * k1, g, k)
    k3 = _derivative(state + 0.5 * dt * k2, g, k)
    k4 = _derivative(state + dt * k3, g, k)
    return state + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def _burst_mask(n: int, n_bursts: int, length: int, rng: np.random.Generator,
                min_start: int = 20) -> np.ndarray:
    # Place `n_bursts` runs of `length` missed frames, apart from each other.
    #
    # Bursts start after `min_start` frames so the filter has had time to lock on
    # (in a real throw, occlusions happen mid-flight, not on frame 1).
    #
    # Parameters:
    #     n:         total number of frames.
    #     n_bursts:  how many gaps to place (fewer if they don't fit).
    #     length:    frames per gap.
    #     rng:       numpy random generator, so placement is reproducible.
    #     min_start: no gap may begin before this frame index.
    # Input: the throw length and the gap settings.
    # Output: (n,) bool array, True where the frame is part of a gap.
    mask = np.zeros(n, dtype=bool)
    hi = n - length
    placed = attempts = 0
    while placed < n_bursts and attempts < 200 and hi > min_start:
        s = int(rng.integers(min_start, hi))
        if not mask[max(0, s - length): s + 2 * length].any():
            mask[s: s + length] = True
            placed += 1
        attempts += 1
    return mask


def generate_throw(cfg: SyntheticConfig | None = None) -> SyntheticThrow:
    # Simulate one throw: true path plus noisy, incomplete detections.
    #
    # Parameters:
    #     cfg: physics, noise and dropout settings. None = SyntheticConfig()
    #          defaults. Its seed makes the result reproducible.
    # Input: a SyntheticConfig (or None for defaults).
    # Output: a SyntheticThrow with per-frame truth and noisy measurements.
    cfg = cfg or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)   # own generator -> reproducible, no global state
    dt = 1.0 / cfg.fps
    n_max = int(round(cfg.duration_s * cfg.fps)) + 1

    angle = np.radians(cfg.launch_angle_deg)
    state = np.array([*cfg.start_pos_m,
                      cfg.launch_speed_mps * np.cos(angle),
                      cfg.launch_speed_mps * np.sin(angle)], dtype=float)

    states = []
    for _ in range(n_max):
        if state[1] < cfg.ball_radius_m:      # hit the ground -> throw is over
            break
        states.append(state)
        state = _rk4_step(state, dt, cfg.gravity_mps2, cfg.drag_per_m)
    states = np.array(states)
    n = len(states)

    true_pos, true_vel = states[:, :2], states[:, 2:]
    true_acc = np.array([_derivative(s, cfg.gravity_mps2, cfg.drag_per_m)[2:] for s in states])
    t = np.arange(n) * dt

    # Is the ball inside the image? (Off-screen balls can't be detected.)
    w, h = cfg.frame_size_px
    scale = PixelScale(cfg.px_per_m, h)
    px = scale.to_pixels(true_pos)
    in_frame = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)

    # Detector imperfections: Gaussian jitter, random misses, occlusion bursts.
    meas = true_pos + rng.normal(0.0, cfg.noise_sigma_m, size=(n, 2))
    random_miss = rng.random(n) < cfg.dropout_rate
    burst_miss = _burst_mask(n, cfg.n_dropout_bursts, cfg.burst_length, rng)
    detected = in_frame & ~random_miss & ~burst_miss
    meas[~detected] = np.nan   # NaN = "no number here"; keeps arrays aligned with frames

    return SyntheticThrow(fps=cfg.fps, t=t, true_pos=true_pos, true_vel=true_vel,
                          true_acc=true_acc, meas=meas, detected=detected,
                          in_frame=in_frame, scale=scale, ball_radius_m=cfg.ball_radius_m,
                          frame_size_px=(w, h))


# ------------------------------------------------------------------------- rendering

def make_background(cfg: SyntheticConfig, rng: np.random.Generator) -> np.ndarray:
    # Sky gradient, grass strip and a yardstick lying on the ground (BGR).
    #
    # Parameters:
    #     cfg: uses frame_size_px (width, height) and px_per_m.
    #     rng: random generator for the background texture noise.
    # Input: the rendering settings and a random generator.
    # Output: (height, width, 3) uint8 BGR image.
    w, h = cfg.frame_size_px
    img = np.zeros((h, w, 3), dtype=np.float32)
    grass_top = int(h * 0.88)
    # Sky: pale blue-grey, lighter near the horizon.
    ramp = np.linspace(0, 1, grass_top, dtype=np.float32)[:, None]
    img[:grass_top] = (np.array([215, 190, 160]) * (1 - ramp) + np.array([235, 225, 210]) * ramp)[:, None, :]
    img[grass_top:] = (60, 130, 70)   # grass green (BGR)
    img += rng.normal(0, 6, size=img.shape).astype(np.float32)   # texture
    img = np.clip(img, 0, 255).astype(np.uint8)

    # Yardstick: white bar with black tick every 0.1 m, on the ground at x=0.2 m.
    scale = PixelScale(cfg.px_per_m, h)
    (u0, v0), (u1, _) = scale.to_pixels(np.array([[0.2, 0.06], [0.2 + YARDSTICK_LENGTH_M, 0.06]]))
    u0, u1, v0 = int(u0), int(u1), int(v0)
    cv2.rectangle(img, (u0, v0 - 6), (u1, v0 + 6), (245, 245, 245), -1)
    for m in np.arange(0, YARDSTICK_LENGTH_M, 0.1):
        u = int(u0 + m * cfg.px_per_m)
        cv2.line(img, (u, v0 - 6), (u, v0), (20, 20, 20), 1)
    return img


def render_frames(throw: SyntheticThrow, cfg: SyntheticConfig | None = None) -> Iterator[np.ndarray]:
    # Yield one BGR frame per throw frame.
    #
    # Frames where `detected` is False show NO ball, simulating occlusion.
    # That's what makes the detector's "ball not found" path testable.
    #
    # Parameters:
    #     throw: the SyntheticThrow whose true positions are drawn.
    #     cfg:   rendering settings (ball color, sensor noise, seed, frame size).
    #            None = SyntheticConfig() defaults; should match what made `throw`.
    # Input: a simulated throw and the rendering settings.
    # Output: yields one (height, width, 3) uint8 BGR frame per throw frame.
    cfg = cfg or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed + 1)
    background = make_background(cfg, rng)
    radius_px = throw.scale.m_to_px(throw.ball_radius_m)
    shadow = tuple(int(c * 0.7) for c in cfg.ball_color_bgr)
    SHIFT = 4                                  # cv2 sub-pixel drawing: coords * 2^4
    f = 1 << SHIFT
    px = throw.scale.to_pixels(throw.true_pos)

    for i in range(throw.n_frames):
        frame = background.copy()
        if throw.detected[i]:
            c = (int(round(px[i, 0] * f)), int(round(px[i, 1] * f)))
            r = int(round(radius_px * f))
            cv2.circle(frame, c, r, shadow, -1, cv2.LINE_AA, SHIFT)            # darker rim
            cv2.circle(frame, c, int(r * 0.85), cfg.ball_color_bgr, -1, cv2.LINE_AA, SHIFT)
        if cfg.sensor_noise_sigma > 0:
            noise = rng.normal(0, cfg.sensor_noise_sigma, frame.shape)
            frame = np.clip(frame + noise, 0, 255).astype(np.uint8)
        yield frame


def write_video(throw: SyntheticThrow, path: str, cfg: SyntheticConfig | None = None) -> None:
    # Save the rendered throw as an .mp4 with the throw's true fps.
    #
    # Parameters:
    #     throw: the SyntheticThrow to render.
    #     path:  output file path (.mp4).
    #     cfg:   rendering settings; None = SyntheticConfig() defaults.
    # Input: a simulated throw, a file path and rendering settings.
    # Output: nothing returned; writes the video file. Raises OSError if the
    #         video writer can't be opened.
    cfg = cfg or SyntheticConfig()
    w, h = cfg.frame_size_px
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), throw.fps, (w, h))
    if not writer.isOpened():
        raise OSError(f"Could not open video writer for {path}")
    try:
        for frame in render_frames(throw, cfg):
            writer.write(frame)
    finally:
        writer.release()
