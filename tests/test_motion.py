"""Generated coordinates are software fixtures only."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fixtures_hybrid import hand
from desktop.dataset import Segment, coverage
import importlib.util
from gesture.camera import Frame
from gesture.motion import MotionGuide, dtw, read_clips, trajectory, validate
from gesture.rules import UNKNOWN


def sweep(direction, n=6):
    h = hand()
    return [
        (i * 50, replace(h, image=h.image + (direction * i / (n - 1) / 3, 0, 0)))
        for i in range(n)
    ]


class Clips(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.guide = MotionGuide(
            self.root / "one.jsonl", "p1", "s1", 1, lighting="daylight"
        )

    def test_resume_and_undo(self):
        g = self.guide
        g.capture(sweep(-1))
        g.skip(640, 480)
        restored = MotionGuide(g.path, "p1", "s1", 1, resume=True)
        self.assertEqual(restored.index, 2)
        self.assertIn("1 skipped", coverage(restored)[1])
        restored.undo()
        self.assertEqual(restored.index, 1)
        self.assertEqual(len(list(read_clips([g.path]))), 1)
        with self.assertRaises(ValueError):
            list(read_clips([g.path, g.path]))
        restored.undo()
        self.assertFalse(g.path.read_text())

    def test_bad_capture(self):
        g = self.guide
        side = sweep(1)
        side[-1] = (250, hand(side="Left"))
        for segment in [side, sweep(1, 3), sweep(1) + [(900, hand())], sweep(1, 101)]:
            with self.assertRaises(ValueError):
                g.capture(segment)
        self.assertEqual(g.index, 0)
        g.capture(sweep(1))
        with self.assertRaises(ValueError):
            validate(dict(g.rows[0], time_ms=[1] * 6))
        segment = Segment()
        segment(Frame(None, [hand(), hand()], 30, 1), None)
        self.assertTrue(segment.error)

    @unittest.skipUnless(
        importlib.util.find_spec("sklearn"), "Install experimental dependencies"
    )
    def test_grouped_validation_and_variable_length(self):
        from evaluate_motion import compare

        g = self.guide
        h = MotionGuide(self.root / "two.jsonl", "p2", "s1", 1)
        for guide, size in [(g, 6), (h, 8)]:
            for label in guide.labels:
                guide.capture(
                    sweep({"Sweep left": -1, "Sweep right": 1, UNKNOWN: 0}[label], size)
                )
                for _ in range(5):
                    guide.skip(640, 480)
        result = compare([g.path, h.path], 0.15)
        self.assertEqual(result["grouping"], "participant")
        self.assertEqual(result["complete"], 6)
        self.assertEqual(result["results"]["DTW"]["false_accepts"], 0)
        self.assertEqual(result["results"]["DTW"]["correct"], 6)
        path = trajectory([h for t, h in sweep(-1)])
        self.assertEqual(dtw(path, path), 0)
