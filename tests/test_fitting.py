"""Synthetic calibration and refusal paths."""

from dataclasses import replace
import unittest

from fixtures_hybrid import hand
from gesture.fitting import Reading, check, suggest


class FitTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            Reading(
                "Right", hand(n).views().image3d.features, 0.2, 15.0, 118.0, 0.1, 0.04
            )
            for n in (4, 0, 2, 4, 4, 0, 1, 2, 4, 3)
        ]
        for i in [3, 8]:
            self.rows[i] = replace(
                self.rows[i],
                features=replace(self.rows[i].features, thumb_index_gap=0.09),
            )

    def test_hold_and_negative_check(self):
        self.assertEqual(suggest(self.rows, 600).hold_ms, 600)
        self.assertEqual(
            suggest([replace(r, drift=0.09) for r in self.rows], 450).hold_ms, 550
        )
        self.rows[-1] = self.rows[0]
        with self.assertRaisesRegex(ValueError, "Unknown"):
            suggest(self.rows, 600)

    def test_instability(self):
        for values in [
            dict(side="Left"),
            dict(drift=0.5),
            dict(brightness=10),
            dict(speed=5),
            dict(span=0.03),
            dict(tilt=80),
        ]:
            with self.assertRaises(ValueError):
                check([*self.rows[:-1], replace(self.rows[-1], **values)])
        with self.assertRaises(ValueError):
            check(self.rows[:4])
