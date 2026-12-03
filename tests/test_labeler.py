import tempfile
import unittest
from pathlib import Path

from balltracker.labeler import LabelSession, choose_frames, load_labels, save_labels


class TestChooseFrames(unittest.TestCase):
    def test_spread_over_range_including_ends(self):
        frames = choose_frames(10, 110, 11)
        self.assertEqual(frames, list(range(10, 111, 10)))

    def test_short_range_gives_every_frame(self):
        self.assertEqual(choose_frames(0, 4, 100), [0, 1, 2, 3, 4])

    def test_bad_range(self):
        with self.assertRaises(ValueError):
            choose_frames(5, 4, 10)


class TestSession(unittest.TestCase):
    def test_centre_then_edge(self):
        s = LabelSession([0, 5])
        self.assertFalse(s.click(10, 20))
        self.assertTrue(s.click(13, 24))
        self.assertEqual(s.labels[0], {"u": 10.0, "v": 20.0, "r": 5.0})

    def test_same_spot_twice_is_ignored(self):
        s = LabelSession([0])
        s.click(10, 20)
        self.assertFalse(s.click(10, 20))
        self.assertNotIn(0, s.labels)

    def test_moving_drops_half_finished_click(self):
        s = LabelSession([0, 5])
        s.click(10, 20)
        s.step(1)
        self.assertIsNone(s.centre)
        self.assertEqual(s.labels, {})

    def test_not_visible_records_none_and_advances(self):
        s = LabelSession([0, 5])
        s.not_visible()
        self.assertEqual((s.labels, s.frame), ({0: None}, 5))

    def test_step_stops_at_ends(self):
        s = LabelSession([0, 5])
        s.step(-1)
        self.assertEqual(s.frame, 0)
        s.step(10)
        self.assertEqual(s.frame, 5)

    def test_resumes_at_first_unlabelled(self):
        self.assertEqual(LabelSession([0, 5, 9], {0: None}).frame, 5)

    def test_redo_removes_label(self):
        s = LabelSession([0], {0: None})
        s.redo()
        self.assertEqual(s.labels, {})


class TestFiles(unittest.TestCase):
    def test_round_trip(self):
        labels = {12: {"u": 1.0, "v": 2.0, "r": 3.0}, 3: None}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sub" / "clip.json"
            save_labels(path, "clip.mp4", labels)
            self.assertEqual(load_labels(path), labels)

    def test_missing_file_is_empty(self):
        self.assertEqual(load_labels("does/not/exist.json"), {})


if __name__ == "__main__":
    unittest.main()
