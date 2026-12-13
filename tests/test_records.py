"""Temporary, synthetic captures for the private schema and guided workflow."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from fixtures_hybrid import hand
from gesture.records import Guide, decode, read_records


class RecordTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "dataset.jsonl"
        self.guide = Guide(self.path, "P01", "S01", 1, lighting="day")

    def test_roundtrip_resume_and_undo(self):
        guide = self.guide
        self.assertTrue(guide.capture([hand()]))
        self.assertFalse(guide.capture([replace(hand(), world=None)]))
        a, b = read_records([self.path])
        self.assertEqual(a.condition, ("Open Palm", 0, "near"))
        self.assertEqual(b.condition, ("Open Palm", 0, "far"))
        self.assertEqual(a.lighting, "day")
        np.testing.assert_array_equal(a.hand.world, hand().world)
        self.assertIsNone(b.hand.world)
        with self.assertRaises(FileExistsError):
            Guide(self.path, "P01", "S01")
        with self.assertRaises(ValueError):
            Guide(self.path, "P02", "S01", resume=True)
        new = Guide(self.path, "P01", "S01", resume=True)
        self.assertEqual(new.index, 1)
        new.undo()
        self.assertEqual(new.index, 1)
        new.undo()
        self.assertEqual(new.index, 0)
        self.assertEqual(list(read_records([self.path])), [])

    def test_invalid_rows(self):
        self.guide.capture([hand()])
        for name, value in (
            ("schema", "x"),
            ("world", [[1]]),
            ("image", np.full((21, 3), np.nan).tolist()),
            ("world", None),
            ("lighting", "full name"),
            ("target_deg", 10),
            ("width", 0),
            ("timestamp", "2026-01-01"),
            ("handedness", "wrong"),
            ("label", "other"),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                decode({**self.guide.rows[0], name: value})
        with self.assertRaisesRegex(ValueError, "Repeated capture"):
            list(read_records([self.path, self.path]))
        self.path.write_text('{"schema":')
        with self.assertRaisesRegex(ValueError, r"jsonl:1:"):
            list(read_records([self.path]))

    def test_abort_is_transactional(self):
        for hands in [[], [hand(), hand()]]:
            with self.assertRaises(ValueError):
                self.guide.capture(hands)
        self.guide.capture([hand()])
        original = self.path.read_bytes()
        with patch("pathlib.Path.replace", side_effect=OSError("disk unavailable")):
            with self.assertRaises(OSError):
                self.guide.capture([hand()])
            with self.assertRaises(OSError):
                self.guide.undo()
        self.assertEqual(self.guide.index, 1)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_completed_session(self):
        self.assertEqual(len(self.guide.plan), 36)
        for _ in self.guide.plan:
            self.guide.capture([hand()])
        self.assertIsNone(self.guide.condition)
        self.guide.undo()
        self.assertEqual(self.guide.condition, ("Unknown", 90, "far"))

    def test_accessible_skip_resume_and_undo(self):
        self.guide.skip(640, 480)
        new = Guide(self.path, "P01", "S01", resume=True)
        self.assertEqual(new.index, 1)
        self.assertIsNone(new.rows[0]["image"])
        self.assertTrue(new.rows[0]["skipped"])
        new.undo()
        self.assertEqual(new.index, 0)
        new.capture([hand()])
        with self.assertRaises(ValueError):
            decode({**new.rows[0], "skipped": True})
