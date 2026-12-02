"""Stage 4: camera geometry and a simulated pan/tilt gimbal.

A gimbal can't point instantly. Two real-world limits matter, and both are
simulated here:

    DELAY   a command takes `delay_ms` to arrive (processing + motor start-up),
            so the gimbal always acts on information that is already old.
    SLEW    each axis can only turn so fast (`max_slew_dps` degrees/second),
            so a far-away target takes time to reach.

Together they mean a gimbal that just "chases" the ball's current position
always lags behind it. Stage 5 shows that aiming at where the ball WILL be
(Kalman `predict_ahead`) removes most of that lag.

ANGLES (degrees, relative to the camera's optical axis, i.e. the image centre)
    pan   + = to the right        tilt  + = up
The gimbal is imagined to sit on the camera, so its angles live in the same
space as the camera's view: (0, 0) = the centre of the image.

CHAIN of conversions used later in the pipeline:
    Kalman position (metres)  --PixelScale-->  pixel (u, v)
                              --CameraModel--> (pan, tilt) in degrees
                              --Gimbal.command--> where the gimbal actually points
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass

from .config import GimbalConfig


@dataclass(frozen=True)
class CameraModel:
    """Pinhole camera: converts between pixels and angles.

    A pinhole camera maps a direction at angle `a` from the optical axis to a
    pixel `f * tan(a)` away from the image centre, where the focal length `f`
    is measured in pixels. We get `f` from the field of view:
        f = (width / 2) / tan(hfov / 2)
    Pan and tilt are computed independently (a good approximation for the
    narrow fields of view of a phone camera).
    """
    width_px: int
    height_px: int
    hfov_deg: float

    @classmethod
    def from_config(cls, cfg: GimbalConfig, width_px: int, height_px: int) -> "CameraModel":
        # Parameters:
        #     cfg:       gimbal settings; camera_hfov_deg is used.
        #     width_px, height_px: video frame size in pixels.
        # Input: the config and the frame size.
        # Output: a CameraModel for that video.
        return cls(width_px, height_px, cfg.camera_hfov_deg)

    @property
    def focal_px(self) -> float:
        # Focal length in pixels (see the class docstring).
        return (self.width_px / 2) / math.tan(math.radians(self.hfov_deg) / 2)

    @property
    def vfov_deg(self) -> float:
        # Vertical field of view in degrees, implied by hfov and the frame shape.
        return math.degrees(2 * math.atan((self.height_px / 2) / self.focal_px))

    def pixel_to_angles(self, u: float, v: float) -> tuple[float, float]:
        # Parameters:
        #     u, v: pixel position (u = x from the left, v = y from the TOP).
        # Input: one pixel.
        # Output: (pan, tilt) in degrees. Right of centre = +pan, above = +tilt.
        pan = math.degrees(math.atan2(u - self.width_px / 2, self.focal_px))
        tilt = math.degrees(math.atan2(self.height_px / 2 - v, self.focal_px))
        return pan, tilt

    def angles_to_pixel(self, pan_deg: float, tilt_deg: float) -> tuple[float, float]:
        # Inverse of pixel_to_angles.
        #
        # Parameters:
        #     pan_deg, tilt_deg: direction relative to the optical axis, in degrees.
        # Input: an (pan, tilt) pair.
        # Output: the pixel (u, v) in that direction (may lie outside the image).
        u = self.width_px / 2 + self.focal_px * math.tan(math.radians(pan_deg))
        v = self.height_px / 2 - self.focal_px * math.tan(math.radians(tilt_deg))
        return u, v

    def angular_radius_deg(self, radius_px: float) -> float:
        # How big an object of `radius_px` looks, as an angle (used for "hit" tests).
        #
        # Parameters:
        #     radius_px: radius in pixels (measured at the image centre).
        # Input: one length in pixels.
        # Output: the angle it spans, in degrees.
        return math.degrees(math.atan(radius_px / self.focal_px))


def angle_distance_deg(a: tuple[float, float], b: tuple[float, float]) -> float:
    # Angular distance between two (pan, tilt) directions, in degrees.
    #
    # Straight-line distance in (pan, tilt) space. Accurate for the small
    # angles involved (tens of degrees at most).
    #
    # Parameters:
    #     a, b: (pan, tilt) pairs in degrees.
    # Input: two directions.
    # Output: the distance between them as a float, in degrees.
    return math.hypot(a[0] - b[0], a[1] - b[1])


class Gimbal(ABC):
    """What any gimbal must do. The simulation implements this today; a real
    pan-tilt unit (servo / serial) could implement the same two methods later,
    and the rest of the pipeline wouldn't change."""

    @abstractmethod
    def command(self, pan_deg: float, tilt_deg: float, t: float) -> None:
        # Ask the gimbal to point at (pan, tilt), at time `t` seconds.
        #
        # Parameters:
        #     pan_deg, tilt_deg: the desired direction in degrees.
        #     t:                 the current time in seconds.
        # Input: a target direction and the time it was requested.
        # Output: nothing; the gimbal will get there subject to its limits.
        ...

    @abstractmethod
    def update(self, t: float) -> tuple[float, float]:
        # Advance the gimbal to time `t` and report where it points now.
        #
        # Parameters:
        #     t: the current time in seconds (must not go backwards).
        # Input: the time.
        # Output: (pan, tilt) the gimbal is actually pointing at, in degrees.
        ...


class SimulatedGimbal(Gimbal):
    def __init__(self, cfg: GimbalConfig, initial: tuple[float, float] = (0.0, 0.0)):
        # Parameters:
        #     cfg:     delay_ms and max_slew_dps are used.
        #     initial: starting (pan, tilt) in degrees.
        # Input: gimbal settings and a start direction.
        # Output: a gimbal that has not moved yet. Call command() and update()
        #         once per video frame.
        self.cfg = cfg
        self.pan, self.tilt = initial
        self._target = initial                     # the command currently in effect
        self._pending: deque = deque()             # (arrival_time, pan, tilt), oldest first
        self._t: float | None = None               # time of the last update()

    @property
    def angles(self) -> tuple[float, float]:
        # Where the gimbal points right now, as (pan, tilt) in degrees.
        return self.pan, self.tilt

    def command(self, pan_deg: float, tilt_deg: float, t: float) -> None:
        # Queue a command. It only takes effect `delay_ms` later.
        #
        # Parameters:
        #     pan_deg, tilt_deg: the desired direction in degrees.
        #     t:                 the time the command is issued, in seconds.
        # Input: a target direction and the issue time.
        # Output: nothing; the command is stored until it arrives.
        self._pending.append((t + self.cfg.delay_ms / 1000.0, pan_deg, tilt_deg))

    def update(self, t: float) -> tuple[float, float]:
        # Advance to time `t`: accept commands that have arrived, then turn
        # toward the newest one as fast as the slew limit allows.
        #
        # Each axis is limited on its own, so a diagonal move isn't slower
        # than a horizontal one. Commands that arrive in the same step
        # overwrite each other (the newest wins), like a real serial link.
        #
        # Parameters:
        #     t: the current time in seconds (must not go backwards).
        # Input: the time.
        # Output: the gimbal's (pan, tilt) at time `t`, in degrees.
        if self._t is None:
            self._t = t
            return self.angles
        if t < self._t:
            raise ValueError("time went backwards")
        dt, self._t = t - self._t, t

        while self._pending and self._pending[0][0] <= t:
            _, pan, tilt = self._pending.popleft()
            self._target = (pan, tilt)

        max_step = self.cfg.max_slew_dps * dt
        self.pan += max(-max_step, min(max_step, self._target[0] - self.pan))
        self.tilt += max(-max_step, min(max_step, self._target[1] - self.tilt))
        return self.angles
