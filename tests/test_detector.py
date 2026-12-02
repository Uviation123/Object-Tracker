"""Tests for the ball detector, using rendered synthetic frames whose true
ball position is known exactly."""

import unittest
from dataclasses import replace
from itertools import islice

import cv2
import numpy as np

from balltracker.config import DetectionConfig, SyntheticConfig
from balltracker.detector import BallDetector, draw_detection
from balltracker.synthetic import generate_throw, make_background, render_frames

NO_FALLBACK = replace(DetectionConfig(), use_bg_subtraction_fallback=False)


def blank(w=320, h=240, bgr=(200, 200, 200)) -> np.ndarray:
    # A plain single-colour BGR image.
    #
    # Parameters:
    #     w, h: image size in pixels.
    #     bgr:  fill colour.
    # Input: size and colour.
    # Output: (h, w, 3) uint8 image.
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = bgr
    return img


class TestShapeFilters(unittest.TestCase):
    def test_finds_orange_disc_centre_and_radius(self):
        img = blank()
        cv2.circle(img, (100, 80), 15, (0, 140, 255), -1, cv2.LINE_AA)
        det = BallDetector(NO_FALLBACK).detect(img)
        self.assertIsNotNone(det)
        self.assertAlmostEqual(det.u, 100, delta=0.6)
        self.assertAlmostEqual(det.v, 80, delta=0.6)
        self.assertAlmostEqual(det.radius_px, 15, delta=1.0)
        self.assertEqual(det.method, "color")

    def test_empty_scene_gives_none(self):
        self.assertIsNone(BallDetector(NO_FALLBACK).detect(blank()))

    def test_rejects_orange_rectangle(self):
        img = blank()
        cv2.rectangle(img, (50, 50), (200, 70), (0, 140, 255), -1)   # long thin bar: not round
        self.assertIsNone(BallDetector(NO_FALLBACK).detect(img))

    def test_rejects_too_small_and_too_big(self):
        small, big = blank(), blank(640, 480)
        cv2.circle(small, (100, 80), 2, (0, 140, 255), -1)
        cv2.circle(big, (300, 240), 150, (0, 140, 255), -1)
        det = BallDetector(NO_FALLBACK)
        self.assertIsNone(det.detect(small))
        self.assertIsNone(det.detect(big))

    def test_picks_the_larger_of_two_balls(self):
        img = blank()
        cv2.circle(img, (60, 60), 8, (0, 140, 255), -1)
        cv2.circle(img, (220, 150), 18, (0, 140, 255), -1)
        det = BallDetector(NO_FALLBACK).detect(img)
        self.assertAlmostEqual(det.u, 220, delta=1)

    def test_red_ball_needs_second_hue_range(self):
        img = blank()
        cv2.circle(img, (100, 80), 15, (30, 20, 200), -1)   # BGR red: hue ~ 178 (wraps)
        self.assertIsNone(BallDetector(NO_FALLBACK).detect(img))
        red = replace(NO_FALLBACK, hsv_lower=(0, 120, 70), hsv_upper=(8, 255, 255),
                      hsv_lower2=(170, 120, 70), hsv_upper2=(179, 255, 255))
        self.assertIsNotNone(BallDetector(red).detect(img))


class TestOnSyntheticVideo(unittest.TestCase):
    def test_colour_detector_matches_truth_within_a_pixel(self):
        cfg = SyntheticConfig()
        th = generate_throw(cfg)
        det = BallDetector(NO_FALLBACK)
        px = th.scale.to_pixels(th.true_pos)
        errors, false_alarms = [], 0
        for i, frame in enumerate(render_frames(th, cfg)):
            d = det.detect(frame)
            if th.detected[i]:
                if d is not None:
                    errors.append(np.hypot(d.u - px[i, 0], d.v - px[i, 1]))
            elif d is not None:
                false_alarms += 1
        self.assertEqual(false_alarms, 0, "must not see a ball in occluded frames")
        self.assertGreater(len(errors), 0.9 * th.detected.sum(), "should find nearly every visible ball")
        self.assertLess(np.median(errors), 1.0)
        self.assertLess(np.max(errors), 3.0)

    def test_background_fallback_finds_uncoloured_ball(self):
        # A grey ball is invisible to the orange colour mask, so only the
        # background-subtraction fallback can find it. We first show the
        # detector some empty-scene frames, like a lead-in on real footage.
        cfg = replace(SyntheticConfig(), ball_color_bgr=(70, 70, 70), sensor_noise_sigma=0.0,
                      dropout_rate=0.0, n_dropout_bursts=0)
        th = generate_throw(cfg)
        det = BallDetector(DetectionConfig())
        empty = make_background(cfg, np.random.default_rng(cfg.seed + 1))
        for _ in range(30):
            det.detect(empty)
        px = th.scale.to_pixels(th.true_pos)
        hits = 0
        for i, frame in enumerate(islice(render_frames(th, cfg), 80)):
            d = det.detect(frame)
            if d is not None and th.in_frame[i] and np.hypot(d.u - px[i, 0], d.v - px[i, 1]) < 4:
                self.assertEqual(d.method, "background")
                hits += 1
        self.assertGreater(hits, 60)


class TestDrawing(unittest.TestCase):
    def test_draw_does_not_modify_input(self):
        img = blank()
        before = img.copy()
        det = BallDetector(NO_FALLBACK)
        draw_detection(img, det.detect(img))
        np.testing.assert_array_equal(img, before)


if __name__ == "__main__":
    unittest.main()
