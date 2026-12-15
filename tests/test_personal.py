"""Constructed coordinate changes exercise controls, never human accuracy."""

import argparse
from dataclasses import replace
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from fixtures_hybrid import hand
from gesture.config import configure, add_options
from gesture.engine import Engine, Output
from gesture.quality import Reliability
from gesture.personal import Lesson, PersonalModel, validate
from gesture.rules import UNKNOWN


def pose(i, negative=False):
    h = hand(3)
    p = h.world.copy()
    p[1:5, 0] += 0.04 * (0.012 * i + (0.43 if negative else 0))
    return replace(h, world=p)


def teach(lesson, i, negative=False):
    h = pose(i, negative)
    v = h.views()
    lesson.add(
        "A" if i % 2 else "B",
        "Wavelet",
        "Hello there",
        "day",
        v,
        Reliability().measure(h, v, 0),
        negative=negative,
    )


def fixture(person="user"):
    lesson = Lesson(person)
    for i in range(6):
        for negative in (True, False):
            teach(lesson, i, negative)
    return lesson


class Learning(unittest.TestCase):
    def test_insufficient_duplicates_and_undo(self):
        lesson = Lesson("P1")
        teach(lesson, 0)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            teach(lesson, 0)
        with self.assertRaisesRegex(ValueError, "second visit"):
            validate([lesson])
        lesson.undo()
        self.assertFalse(lesson.meanings)
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            teach(lesson, 1)
            teach(lesson, 250)

    def test_grouping(self):
        report = validate([fixture()])
        self.assertEqual(report["grouping"], "session")
        self.assertTrue(report["eligible"])
        self.assertIn("nearest", report["results"])
        other = fixture("other")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate([fixture(), other])
        for row in other.rows:
            row.x[11] += 0.01
        cross = validate([fixture(), other])
        self.assertEqual(cross["grouping"], "participant")
        self.assertFalse(cross["eligible"])

    def test_versions_and_manual_activation(self):
        with TemporaryDirectory() as tmp:
            lesson = fixture()
            first = lesson.publish(tmp)
            second = lesson.publish(tmp)
            self.assertNotEqual(first, second)
            model = PersonalModel.load(first)
            self.assertEqual(model.predict(pose(0, True).views()).label, UNKNOWN)
            self.assertEqual(model.predict(hand().views()).label, UNKNOWN)
            self.assertEqual(
                model.predict(replace(pose(2), handedness="Left").views()).label,
                UNKNOWN,
            )
            e = Engine(hold_ms=200)
            self.assertEqual(e.update([pose(4)], 0).decision.label, UNKNOWN)
            e.set_personal(model)
            events = [e.update([pose(4)], 100 * i).event for i in range(1, 9)]
            self.assertEqual([x for x in events if x], ["Wavelet"])
            output = Output(e.phrases({}), Mock())
            self.assertEqual(output.confirm("Wavelet"), "Hello there")
            e.set_personal(None)
            self.assertEqual(e.update([pose(4)], 900).decision.label, UNKNOWN)
            data = json.loads(second.read_text())
            data["validation"]["eligible"] = False
            second.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                PersonalModel.load(second)
            parser = argparse.ArgumentParser()
            add_options(parser)
            args = parser.parse_args(["--personal", str(second)])
            args.developer = False
            engine, description = configure(args)
            self.assertIsNone(engine.personal)
            self.assertIn("Fallback", description)
            self.assertEqual(PersonalModel.load(first).meanings, lesson.meanings)

    def test_near_misses_block_publication(self):
        lesson = fixture()
        for row in lesson.rows:
            if row.label == UNKNOWN:
                row.x[3:15] = pose(4).views().world3d.vector("local")[3:15].tolist()
        self.assertFalse(validate([lesson])["eligible"])
        with (
            TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "Held-out"),
        ):
            lesson.publish(tmp)
