import unittest

import numpy as np

from balltracker.calibration import PixelScale
from balltracker.evaluate import evaluate, format_report
from balltracker.gimbal import CameraModel

CAM = CameraModel(640, 480, 66.0)
SCALE = PixelScale(100.0, 480)


def make_log(detections_px):
    n = len(detections_px)
    det_m = SCALE.to_world(np.array(detections_px, dtype=float))
    on_target = np.array([CAM.pixel_to_angles(100, 100)] * n)
    return {"t": np.arange(n) / 30, "truth_m": det_m, "chase": on_target + 5.0, "predict": on_target,
            "pred_m": np.tile(SCALE.to_world(np.array([100.0, 100.0])), (n, 1)),
            "hold_m": np.tile(SCALE.to_world(np.array([200.0, 100.0])), (n, 1))}


class TestEvaluate(unittest.TestCase):
    def test_counts_and_scores(self):
        nan = (np.nan, np.nan)
        log = make_log([(103, 104), (400, 400), nan, (50, 50)])
        ball = {"u": 100.0, "v": 100.0, "r": 10.0}
        ev = evaluate(log, {0: ball, 1: ball, 2: ball, 3: None, 99: ball}, CAM, SCALE, shift=1)
        self.assertEqual((ev.visible, ev.hidden, ev.found, ev.correct, ev.false_alarms), (3, 1, 2, 1, 1))
        self.assertAlmostEqual(ev.centre_err_px.median, 5.0)
        self.assertEqual(ev.aim["predict"].hit_rate, 1.0)
        self.assertEqual(ev.aim["chase"].hit_rate, 0.0)
        self.assertAlmostEqual(ev.forecast_cm.median, 0.0)
        self.assertAlmostEqual(ev.hold_cm.median, 100.0)

    def test_empty_labels_still_format(self):
        ev = evaluate(make_log([(100, 100)]), {}, CAM, SCALE, shift=1)
        self.assertIn("no frames to score", format_report(ev))


if __name__ == "__main__":
    unittest.main()
