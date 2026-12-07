"""Stage 10: live webcam mode.

    python -m balltracker track --webcam          (q or Esc to stop)

The difference from a video file is TIME. A file has a fixed frame rate, so
dt = 1/fps. A webcam delivers frames irregularly (auto-exposure, USB, CPU load),
so each frame is stamped when it arrives and dt is the measured gap. The Kalman
filter and the gimbal both use those stamps.

Not modelled: the camera's own lag. The picture is already some tens of
milliseconds old when it arrives, so real hardware would need that added to the
look-ahead.
"""

from __future__ import annotations

import time
from typing import Callable, Iterator

import numpy as np

from .calibration import PixelScale
from .detector import BallDetector


def webcam_frames(cap, detector: BallDetector, scale: PixelScale, stop: Callable[[], bool],
                  clock: Callable[[], float] = time.perf_counter) -> Iterator[tuple]:
    # Yield live frames for run_pipeline until the camera fails or stop() is true.
    #
    # Parameters:
    #     cap:      an opened cv2.VideoCapture (anything with .read()).
    #     detector: the ball detector.
    #     scale:    pixels -> metres.
    #     stop:     checked before each read; True ends the stream.
    #     clock:    seconds; replaced in tests.
    # Input: a camera.
    # Output: (frame, z, ball_px, ball_radius_px, t) per frame, t = seconds since
    #         the first frame, taken as soon as the frame arrives (before
    #         detection, whose duration varies).
    t0 = None
    while not stop():
        ok, frame = cap.read()
        if not ok:
            return
        now = clock()
        t0 = now if t0 is None else t0
        det = detector.detect(frame)
        if det is None:
            yield frame, None, None, 0.0, now - t0
        else:
            yield (frame, scale.to_world(np.array([det.u, det.v])), (det.u, det.v),
                   det.radius_px, now - t0)
