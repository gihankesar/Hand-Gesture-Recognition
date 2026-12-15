"""Simulated geometry tests only."""

from dataclasses import replace
import unittest

import numpy as np

from fixtures_hybrid import hand
from gesture.sdk import Recognizer
from gesture.movement import direction, signature
from gesture.tracking import Association
from gesture.rules import UNKNOWN


def at(x, side="Right"):
    original = hand(side=side)
    return replace(original, image=original.image + (x - 0.5, 0, 0))


class Tracking(unittest.TestCase):
    def test_crossing_and_reorder(self):
        tracker = Association()
        for i, (a, b) in enumerate(
            [(0.28, 0.72), (0.4, 0.6), (0.52, 0.48), (0.65, 0.35)]
        ):
            hands = [at(a, "Left"), at(b)]
            tracker.update(hands[::-1] if i % 2 else hands, i * 80)
            self.assertEqual(tracker.visible, (2, 1) if i % 2 else (1, 2))
        tracker.update([at(0.31)], 320)
        self.assertEqual(tracker.visible, (2,))
        tracker.update([at(0.72, "Left"), at(0.27)], 400)
        self.assertEqual(tracker.visible, (1, 2))
        tracker.update([], 680)
        self.assertFalse(tracker.tracks)

    def test_invalid_or_ambiguous(self):
        tracker = Association()
        tracker.update([at(0.2, "Unknown"), at(0.8, "Unknown")], 0)
        self.assertIsNone(tracker.update([at(0.5, "Unknown")], 80))
        self.assertTrue(tracker.ambiguous)
        self.assertIsNone(tracker.update([at(0.3), replace(hand(), image=None)], 120))

    def test_relative_motion_never_speaks(self):
        api = Recognizer(research=True, hold_ms=50)
        still = api.push(0, [at(0.4), at(0.6, "Left")])
        self.assertEqual(still.observation.pair.hypothesis, "Both palms")
        opening = api.push(80, [at(0.28), at(0.72, "Left")])
        self.assertEqual(opening.observation.pair.hypothesis, "Spread apart")
        self.assertAlmostEqual(opening.observation.pair.synchrony, 1)
        for i in range(2, 12):
            self.assertIsNone(api.push(i * 80, [at(0.28), at(0.72, "Left")]).event)


class Movement(unittest.TestCase):
    def test_one_segment_and_arbitration(self):
        api = Recognizer(arbitrate=True, hold_ms=120)
        positions = [0.32, 0.32, 0.38, 0.44, 0.5, 0.56, 0.62, 0.68] + [0.68] * 7
        rows = list(api.stream((i * 50, [at(x)]) for i, x in enumerate(positions)))
        motions = [r.observation.motion for r in rows if r.observation.motion]
        self.assertEqual(len(motions), 1)
        self.assertEqual(motions[0].label, "Sweep right")
        self.assertEqual(len(motions[0].features), 14)
        self.assertFalse(any(r.event for r in rows))
        self.assertTrue(all(np.isfinite(motions[0].features)))

    def test_sdk_raw_and_recovery(self):
        h = hand()
        raw = dict(
            image=h.image.tolist(),
            world=h.world.tolist(),
            width=640,
            height=480,
            side="Right",
        )
        sdk = Recognizer()
        for t in [0, 100, 200, 300, 400, 500, 600]:
            self.assertIsNone(sdk.push(t, [raw]).event)
        with self.assertRaises(ValueError):
            sdk.push(610, [dict(raw, image=[[1]])])
        self.assertIsNone(sdk.push(700, [raw]).event)
        with self.assertRaises(ValueError):
            sdk.push(700, [raw])
        self.assertIsNone(sdk.push(800, [h]).observation)
        self.assertEqual(sdk.registry["schema"], "gesture.registry/2")

    def test_reversal_or_gap(self):
        self.assertEqual(
            direction(np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 0.0]])), UNKNOWN
        )
        with self.assertRaises(ValueError):
            signature([[0, 0]] * 3, [0, 1, 1], [0] * 3)
        sdk = Recognizer(research=True)
        sdk.push(0, [at(0.3)])
        self.assertTrue(sdk.push(40, [at(0.5)]).observation.moving)
        self.assertFalse(sdk.push(450, [at(0.8)]).observation.moving)
