import unittest

import numpy as np

from balltracker.config import default_config
from balltracker.overlay import SideBySide
from balltracker.pipeline import run_pipeline
from balltracker.synthetic import generate_throw


def run_synthetic(on_frame=None):
    cfg = default_config()
    throw = generate_throw(cfg.synthetic)
    w, h = throw.frame_size_px
    blank = np.zeros((h, w, 3), np.uint8)
    truth = throw.scale.to_pixels(throw.true_pos)
    frames = ((blank, z, (float(p[0]), float(p[1])), 8.0)
              for (_, _, z), p in zip(throw.measurements(), truth))
    log, lead = run_pipeline(cfg, frames, w, h, throw.fps, throw.scale, time_source=False, on_frame=on_frame)
    return throw, log, lead


class TestPipeline(unittest.TestCase):
    def test_one_row_per_frame_and_predict_beats_chase(self):
        throw, log, lead = run_synthetic()
        self.assertTrue(all(len(v) == throw.n_frames for v in log.values()))
        self.assertAlmostEqual(lead, 0.1)
        self.assertLess(np.nanmean(log["err_predict"]), np.nanmean(log["err_chase"]))

    def test_empty_source(self):
        cfg = default_config()
        throw = generate_throw(cfg.synthetic)
        log, _ = run_pipeline(cfg, [], 640, 480, 240.0, throw.scale)
        self.assertEqual(len(log["t"]), 0)

    def test_side_by_side_is_double_width(self):
        view, shapes = SideBySide(5), []
        run_synthetic(lambda frame, r: shapes.append((frame.shape, view.draw(frame, r).shape)))
        (h, w, _), out = shapes[-1]
        self.assertEqual(out, (h, 2 * w, 3))
        self.assertEqual(len(view.trail), 5)


if __name__ == "__main__":
    unittest.main()
