import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                                   # no windows during tests

import cv2
import numpy as np

from balltracker.__main__ import main
from balltracker.config import default_config
from balltracker.radar.charts import compare_with_truth, plot_radar_accuracy
from balltracker.radar.interface import Detection, RadarFrame
from balltracker.radar.params import derive_params
from balltracker.radar.processing import speed_axis
from balltracker.radar.scene import lift_throw
from balltracker.radar.simulated import SimulatedRadar
from balltracker.radar.viz import (RadarScreen, camera_panel, compose, polar_to_screen, range_doppler_image,
                                   rd_to_pixel, sweep_angle)
from balltracker.synthetic import generate_throw

CFG = default_config()
P = derive_params(CFG.radar)


def det(range_m=6.0, speed=3.0, angle=10.0, snr=25.0):
    return Detection(t=0.0, range_m=range_m, speed_mps=speed, angle_deg=angle, snr_db=snr)


class TestHeatmap(unittest.TestCase):
    def test_pixel_mapping_corners(self):
        rect, top, bottom = (56, 44, 410, 392), 27.0, -27.0
        self.assertEqual(rd_to_pixel(0, top, rect, 12.0, top, bottom), (56.0, 44.0))
        self.assertEqual(rd_to_pixel(12.0, bottom, rect, 12.0, top, bottom), (466.0, 436.0))
        x, y = rd_to_pixel(6.0, 0.0, rect, 12.0, top, bottom)
        self.assertEqual((x, y), (261.0, 240.0))

    def test_image_and_detection_circle(self):
        power = np.random.default_rng(0).exponential(1.0, (128, 256))
        before = power.copy()
        plain = range_doppler_image(power, P, CFG.radar, [])
        marked = range_doppler_image(power, P, CFG.radar, [det(6.0, 3.0)])
        np.testing.assert_array_equal(power, before)
        self.assertEqual((plain.shape, plain.dtype), ((480, 480, 3), np.uint8))
        changed = np.argwhere((plain != marked).any(axis=2))
        speeds = speed_axis(128, P.speed_resolution_mps)
        x, y = rd_to_pixel(6.0, 3.0, (56, 44, 410, 392), P.max_range_m,
                           speeds[0] + P.speed_resolution_mps / 2, speeds[-1] - P.speed_resolution_mps / 2)
        # Only pixels near the detection changed, and they sit on a circle of radius ~11 around it.
        dist = np.hypot(changed[:, 1] - x, changed[:, 0] - y)
        self.assertGreater(len(changed), 20)
        self.assertLess(dist.max(), 16)
        self.assertGreater(dist.min(), 6)

    def test_bright_cell_gets_a_brighter_colour(self):
        power = np.ones((128, 256))
        power[40, 100] = 1e4
        img = range_doppler_image(power, P, CFG.radar, [])
        x, y = 56 + 100.5 / 256 * 410, 44 + 40.5 / 128 * 392          # centre of cell (row 40, column 100)
        near = img[int(y) - 3:int(y) + 4, int(x) - 3:int(x) + 4]               # a cell is only ~1.6 px wide
        far = img[int(y) + 30:int(y) + 37, int(x) + 30:int(x) + 37]
        self.assertGreater(int(near[:, :, 1].max()), 200)                      # viridis yellow: high green
        self.assertLess(int(far[:, :, 1].max()), 100)                          # noise floor: dark purple


class TestRadarScreen(unittest.TestCase):
    def test_polar_to_screen(self):
        origin = (240.0, 446.0)
        self.assertEqual(polar_to_screen(5, 0, origin, 20.0), (240.0, 346.0))          # straight up
        x, y = polar_to_screen(5, 90, origin, 20.0)
        self.assertAlmostEqual(x, 340.0)
        self.assertAlmostEqual(y, 446.0)
        self.assertLess(polar_to_screen(5, -30, origin, 20.0)[0], 240.0)                # negative = left

    def test_sweep_angle_is_a_triangle_wave(self):
        self.assertEqual(sweep_angle(0.0), (-60.0, 1))
        self.assertEqual(sweep_angle(2.0), (0.0, 1))
        self.assertEqual(sweep_angle(4.0)[0], 60.0)
        self.assertEqual(sweep_angle(6.0), (0.0, -1))
        self.assertAlmostEqual(sweep_angle(8.0)[0], -60.0)

    def test_blip_appears_then_fades_away(self):
        screen = RadarScreen(P.max_range_m)
        empty = screen.render(-55.0, 1)
        screen.add_frame([det(6.0, 3.0, 20.0)])
        x, y = polar_to_screen(6.0, 20.0, screen.origin, screen.px_per_m)
        fresh = screen.render(-55.0, 1)
        self.assertEqual(fresh.shape, (480, 480, 3))
        self.assertGreater(int(fresh[int(y), int(x)].sum()), int(empty[int(y), int(x)].sum()) + 150)
        for _ in range(screen.fade):                                    # blip ages out of the history
            screen.add_frame([])
        np.testing.assert_array_equal(screen.render(-55.0, 1)[int(y), int(x)], empty[int(y), int(x)])

    def test_trail_joins_successive_blips(self):
        screen = RadarScreen(P.max_range_m)
        screen.add_frame([det(7.0, 3.0, 0.0)])
        screen.add_frame([det(6.0, 3.0, 0.0)])
        with_trail = screen.render(-55.0, 1)
        mx, my = polar_to_screen(6.5, 0.0, screen.origin, screen.px_per_m)   # between the two blips
        base = RadarScreen(P.max_range_m).render(-55.0, 1)
        self.assertGreater(int(with_trail[int(my), int(mx)].sum()), int(base[int(my), int(mx)].sum()) + 30)


class TestPanels(unittest.TestCase):
    def test_camera_panel(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        out = camera_panel(frame, (300.0, 200.0), 640.0, height=480)
        self.assertEqual(out.shape, (480, 853, 3))
        self.assertEqual(frame.sum(), 0)                                # input untouched
        col = out[240, int(640 * 480 / 720)]
        self.assertGreater(int(col[2]), 100)                            # orange line (BGR: red channel high)

    def test_compose_stacks_at_one_height(self):
        a, b = np.zeros((480, 100, 3), np.uint8), np.zeros((240, 50, 3), np.uint8)
        out = compose([a, b], height=480)
        self.assertEqual(out.shape, (480, 100 + 2 + 100, 3))            # b doubled in size, 2 px divider


class TestCharts(unittest.TestCase):
    def setUp(self):
        self.track = lift_throw(generate_throw(CFG.synthetic), CFG.radar_scene)
        self.radar = SimulatedRadar(CFG.radar, CFG.radar_scene, CFG.cfar, self.track)

    def test_compare_with_truth(self):
        frames = list(self.radar.frames())
        frames[5] = RadarFrame(frames[5].t, [])                         # one missed frame
        cmp = compare_with_truth(frames, self.track, CFG.radar_scene)
        self.assertTrue(all(len(v) == len(frames) for v in cmp.values()))
        self.assertTrue(np.isnan(cmp["det_range"][5]))
        self.assertFalse(np.isnan(cmp["true_range"][5]))
        ok = ~np.isnan(cmp["det_range"])
        self.assertLess(np.abs(cmp["det_range"][ok] - cmp["true_range"][ok]).max(), P.range_resolution_m)

    def test_plot_has_six_panels_and_saves(self):
        cmp = compare_with_truth(list(self.radar.frames()), self.track, CFG.radar_scene)
        with tempfile.TemporaryDirectory() as d:
            fig = plot_radar_accuracy(cmp, P, CFG.radar, Path(d) / "c.png")
            self.assertEqual(len(fig.axes), 6)
            self.assertGreater((Path(d) / "c.png").stat().st_size, 10_000)
        import matplotlib.pyplot as plt
        plt.close(fig)


class TestShowCommand(unittest.TestCase):
    def test_writes_video_and_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(main(["radar", "show", "--no-show", "--substeps", "2", "--out", d]), 0)
            video = cv2.VideoCapture(str(Path(d) / "radar_view.mp4"))
            frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
            video.release()
            self.assertEqual(frames, 24 * 2)
            self.assertGreater((Path(d) / "radar_view.png").stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()
