"""Synthetic streams for the experimental output policy."""

from dataclasses import replace
import unittest
from unittest.mock import Mock

from fixtures_hybrid import hand
from gesture.decisions import decide, Decision, reject
from gesture.engine import Engine, Output
from gesture.rules import UNKNOWN


class EngineTests(unittest.TestCase):
    def test_fallback_and_conflict(self):
        views = hand().views()
        self.assertEqual(decide(views, None, "agreement").label, "Open Palm")
        model = Mock()
        for decision in (
            Decision("Fist", "test", 0.95),
            reject("Weak vote", 0.01),
            Decision("Open Palm", "test", 0.9, True),
        ):
            model.predict.return_value = decision
            self.assertEqual(decide(views, model, "agreement").label, UNKNOWN)
            engine = Engine(model, hold_ms=50)
            for t in range(0, 1000, 100):
                self.assertIsNone(engine.update([hand()], t).event)
        model.predict.return_value = Decision("Open Palm", "test", 0.9)
        self.assertEqual(decide(views, model, "agreement").label, "Open Palm")

    def test_reset_on_ambiguity_side_switch_pause_and_gap(self):
        for interruption in (
            "invalid",
            "multiple",
            "switch",
            "pause",
            "stall",
            "missing",
            "change",
        ):
            with self.subTest(interruption=interruption):
                e = Engine(hold_ms=200)
                for t in (0, 100, 200, 300):
                    self.assertIsNone(e.update([hand()], t).event)
                if interruption == "pause":
                    e.interrupt()
                poses = {
                    "invalid": [replace(hand(), world=None, image=None)],
                    "multiple": [hand(), hand()],
                    "switch": [hand(side="Left")],
                    "missing": [],
                    "change": [hand(0)],
                }
                step = e.update(
                    poses.get(interruption, [hand()]),
                    600 if interruption == "stall" else 400,
                )
                self.assertIsNone(step.event)
                self.assertEqual(step.progress, 0)

    def test_release_and_output(self):
        e = Engine(hold_ms=100, release_ms=200)
        voice = Mock()
        output = Output({"Open Palm": "Water, please."}, voice)
        for t in range(0, 600, 100):
            output.confirm(e.update([hand()], t).event)
        self.assertEqual(output.transcript.messages, ["Water, please."])
        voice.speak.assert_not_called()
        output.set_voice(True)
        e.interrupt()
        for t in range(600, 1100, 100):
            self.assertIsNone(e.update([hand()], t).event)
        for t in (1100, 1200, 1300):
            e.update([], t)
        for t in range(1400, 2000, 100):
            output.confirm(e.update([hand()], t).event)
        voice.speak.assert_called_once_with("Water, please.")
        output.undo()
        self.assertEqual(len(output.transcript.messages), 1)
        output.clear()
        self.assertFalse(output.transcript.messages)
        self.assertIsNone(output.confirm(UNKNOWN))
        self.assertEqual(voice.stop.call_count, 2)

    def test_palm_veto_never_emits_four_fingers(self):
        from gesture.decisions import guard_palm

        views = hand().views()
        adaptive = Mock(margin=0.2)
        for score in (None, -1.0, 0.2, float("nan")):
            adaptive.score.return_value = score
            self.assertEqual(
                guard_palm(Decision("Open Palm", ""), views, adaptive).label, UNKNOWN
            )
        adaptive.score.return_value = 0.3
        e = Engine(adaptive=adaptive, hold_ms=100)
        for t in (0, 100, 200, 300):
            result = e.update([hand()], t)
        self.assertEqual(result.event, "Open Palm")
        self.assertEqual(
            guard_palm(Decision("Point", ""), views, adaptive).label, "Point"
        )
