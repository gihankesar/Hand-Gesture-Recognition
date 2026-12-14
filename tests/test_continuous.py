"""Deterministic scripted observations, never training data."""

import unittest

from evaluate_transitions import evaluate, scenarios, METHODS
from fixtures_hybrid import hand
from gesture.continuous import ContinuousConfirmation
from gesture.engine import Engine
from gesture.rules import UNKNOWN


class ContinuousTests(unittest.TestCase):
    def test_direct_release_and_ambiguity(self):
        for sequence, expected in [
            ("ABC", "ABC"),
            ("ABA", "ABA"),
            ("A?A", "A"),
            ("AAAAA", "A"),
            ("A-A", "AA"),
            ("A+A", "A"),
            ("A?B", "AB"),
        ]:
            e = Engine(hold_ms=200, release_ms=200)
            poses = {
                "A": [hand()],
                "B": [hand(0)],
                "C": [hand(1)],
                "-": [],
                "+": [hand(), hand()],
            }
            result = []
            for i, letter in enumerate(sequence):
                for j in range(6):
                    update = e.update(poses.get(letter, [hand(3)]), i * 600 + j * 100)
                    if update.event:
                        result.append(update.event)
            self.assertEqual(
                result,
                [{"A": "Open Palm", "B": "Fist", "C": "Point"}[x] for x in expected],
            )

    def test_hold_needs_fresh_evidence(self):
        for interruption in ([UNKNOWN], ["Fist", "Point"], [], None):
            gate = ContinuousConfirmation(300, 300)
            for i in range(7):
                gate.update(["Open Palm" if i < 4 else "Point"], 100 * i)
            if interruption is None:
                gate.interrupt()
            else:
                gate.update(interruption, 700)
            for t in (800, 900, 1000):
                self.assertIsNone(gate.update(["Point"], t))
            self.assertEqual(gate.update(["Point"], 1100), "Point")
            gate.update([], 1200)
            gate.update([], 1900)
            self.assertEqual(gate.latched, "Point")
            with self.assertRaises(ValueError):
                gate.update([], 1500)

    def test_oscillation(self):
        g = ContinuousConfirmation()
        for n in range(80):
            self.assertIsNone(g.update([("Open Palm", "Fist")[n % 2]], 40 * n))
        self.assertIsNone(g.update(["Fist"], 4000))

    def test_strategy_comparison(self):
        results = {m: evaluate(list(scenarios()), m) for m in METHODS}
        self.assertEqual(results["continuous"]["missed"], 0)
        self.assertEqual(results["continuous"]["unintended"], 0)
        self.assertGreater(results["original"]["missed"], 0)
