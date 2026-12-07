"""R6: what the rest of the project sees of a radar. THE SWAP POINT.

Everything downstream (Kalman filter, plots, overlays) talks only to a `RadarSource`
and the `Detection` objects it yields. SimulatedRadar (simulated.py) implements it by
generating and processing signals in software. A driver for a real TI IWR6843 would
implement the same two things by reading the board's serial output (its demo firmware
already runs the range/Doppler FFTs, clutter removal, CFAR and angle estimation on the
chip, and reports a list of detected points per frame). Nothing downstream changes.

Units and sign conventions (a real driver must follow them too):
  t          seconds, the time the detection refers to (middle of the frame's chirps)
  range_m    metres, straight-line distance
  speed_mps  metres per second, POSITIVE when the target approaches the radar
  angle_deg  degrees, positive toward +x (to the right); the antenna row only
             measures this one direction (azimuth-like), see scene.true_polar
  snr_db     rough signal-to-noise ratio of the detection
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Protocol, runtime_checkable


@dataclass(frozen=True)
class Detection:
    """One detected target in one radar frame (a "point" in TI's terminology)."""
    t: float
    range_m: float
    speed_mps: float
    angle_deg: float
    snr_db: float


@dataclass(frozen=True)
class RadarFrame:
    """Everything one radar frame reported. detections may be empty."""
    t: float                                   # frame timestamp, same clock as Detection.t
    detections: list[Detection] = field(default_factory=list)


@runtime_checkable
class RadarSource(Protocol):
    """Anything that produces radar frames: the simulator now, a TI board later."""
    frame_period_s: float

    def frames(self) -> Iterator[RadarFrame]:
        # Yield one RadarFrame per radar frame, in time order, until the source ends
        # (the simulated throw finishes, or the real board is stopped).
        #
        # Parameters: none.
        # Input: nothing.
        # Output: an iterator of RadarFrame.
        ...
