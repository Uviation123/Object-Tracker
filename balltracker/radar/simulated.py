"""R6: the SIMULATED radar as a RadarSource.

Replays a ball track through the full software chain: for each radar frame, generate
the raw signal (signal_sim), then process it exactly as the chip's firmware would
(processing.detect_frame), and report detections. Nothing here is real hardware.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np

from ..config import CFARConfig, RadarConfig, RadarSceneConfig
from .interface import RadarFrame
from .params import RadarParams, derive_params
from .processing import detect_frame
from .scene import BallTrack3D, radar_frame_times
from .signal_sim import ball_target, simulate_frame, static_targets


class SimulatedRadar:
    """Implements RadarSource. Simulation-only extras (not part of the interface):
    `params`, and `last_power` (the latest range-Doppler power map, for the visuals)."""

    def __init__(self, rcfg: RadarConfig, scene: RadarSceneConfig, cfar: CFARConfig, track: BallTrack3D):
        # Parameters:
        #     rcfg:  radar settings.  scene: radar position, echo strength, clutter, seed.
        #     cfar:  detection settings.  track: the ball's 3D path to replay.
        # Input: configuration and a ball track.
        # Output: a radar ready to yield frames.
        self.rcfg, self.scene, self.cfar, self.track = rcfg, scene, cfar, track
        self.params: RadarParams = derive_params(rcfg)
        self.frame_period_s = 1.0 / rcfg.frame_rate_hz
        self.last_power: np.ndarray | None = None

    def frames(self) -> Iterator[RadarFrame]:
        # One RadarFrame per radar frame while the ball is in flight. Reproducible:
        # frame k uses noise seed (scene.seed + k).
        #
        # Parameters: none.
        # Input: nothing.
        # Output: iterator of RadarFrame (timestamp = start of the frame's chirps).
        clutter = static_targets(self.scene)
        for k, t in enumerate(radar_frame_times(self.track, self.rcfg.frame_rate_hz)):
            ball = ball_target(self.track, float(t), self.scene)
            cube = simulate_frame(self.rcfg, self.params, self.scene,
                                  ([ball] if ball else []) + clutter,
                                  np.random.default_rng(self.scene.seed + k))
            detections, self.last_power = detect_frame(cube, self.rcfg, self.params, self.cfar, float(t))
            yield RadarFrame(t=float(t), detections=detections)
