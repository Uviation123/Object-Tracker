import unittest

import numpy as np

from balltracker.calibration import PixelScale
from balltracker.config import default_config
from balltracker.pipeline import run_pipeline
from balltracker.webcam import webcam_frames

SCALE = PixelScale(100.0, 100)


class FakeCamera:
    def __init__(self, n):
        self.left = n

    def read(self):
        self.left -= 1
        return (True, np.zeros((100, 100, 3), np.uint8)) if self.left >= 0 else (False, None)


class NoBall:
    def detect(self, frame):
        return None


class TestWebcam(unittest.TestCase):
    def test_timestamps_start_at_zero_and_follow_the_clock(self):
        times = iter([5.0, 5.03, 5.1])
        out = list(webcam_frames(FakeCamera(3), NoBall(), SCALE, lambda: False, lambda: next(times)))
        np.testing.assert_allclose([item[4] for item in out], [0.0, 0.03, 0.1])

    def test_stop_ends_stream(self):
        self.assertEqual(list(webcam_frames(FakeCamera(3), NoBall(), SCALE, lambda: True)), [])

    def test_pipeline_uses_measured_dt(self):
        # A ball moving at exactly 1 m/s, sampled at uneven times.
        times = np.cumsum([0.0] + [0.02, 0.06, 0.03] * 20)
        frames = [(None, np.array([0.1 + 0.2 * t, 0.5]), None, 0.0, t) for t in times]
        log, _ = run_pipeline(default_config(), frames, 100, 100, 30.0, SCALE)
        np.testing.assert_allclose(log["t"], times)
        # 150 ms forecast should be 3 cm ahead of the current position.
        self.assertAlmostEqual(log["pred_m"][-1, 0] - log["hold_m"][-1, 0], 0.03, delta=0.005)


if __name__ == "__main__":
    unittest.main()
