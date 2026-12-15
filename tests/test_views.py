import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from evaluate_selection import compare
from fixtures_hybrid import hand
from gesture.views import from_result, preferred


class ViewTests(unittest.TestCase):
    def test_consistent_units_and_invariance(self):
        h = hand(side="Left")
        views = h.views()
        self.assertEqual(views.handedness, "Left")
        self.assertEqual(views.select("auto"), "image3d")
        rotated = replace(
            h, world=h.world @ [[0, 0, 1], [0, 1, 0], [-1, 0, 0]] * 2 + 5
        ).views()
        self.assertAlmostEqual(rotated.world3d.local.palm_orientation, 90)
        for kind, size in [
            ("thumb", 5),
            ("geometry", 15),
            ("local", 63),
            ("hybrid", 78),
        ]:
            a, b = np.split(views.vector("paired", kind), 2)
            self.assertEqual(len(a), size)
            np.testing.assert_allclose(a, b, atol=1e-5)
            np.testing.assert_allclose(rotated.vector("world3d", kind), b, atol=1e-5)

    def test_fallback_is_not_feature_substitution(self):
        for bad in [None, np.zeros((21, 3)), np.full((21, 3), np.inf), [[1, 2]]]:
            views = replace(hand(), world=bad).views()
            self.assertEqual(views.select("world3d"), "image3d")
            self.assertIsNone(views.vector("world3d", "geometry"))
            self.assertIsNone(views.vector("paired", "geometry"))
            self.assertIsNone(
                replace(hand(), image=None, world=bad).views().select("auto")
            )

    def test_detector_lists(self):
        image = [SimpleNamespace(x=x, y=y, z=z) for x, y, z in hand().image]
        result = SimpleNamespace(
            hand_landmarks=[image, []],
            handedness=[[SimpleNamespace(category_name="Right")]],
        )
        a, b = from_result(result, 640, 480)
        self.assertEqual(a.handedness, "Right")
        self.assertTrue(a.views().image3d.valid)
        self.assertIsNone(a.world)
        self.assertEqual(b.handedness, "Unknown")
        self.assertIsNone(b.views().select("auto"))

    def test_paired_selection(self):
        self.assertEqual(preferred(45), "world3d")
        rows = [
            dict(
                valid="1",
                target_ok="1",
                condition="a",
                elapsed_s="1",
                hand="Left",
                mode=m,
                tilt_deg="52",
                local_rms=str(r),
            )
            for m, r in [("image3d", 1), ("world3d", 0.3)]
        ]
        invalid = [{**row, "elapsed_s": "2", "local_rms": "broken"} for row in rows]
        n, means = compare(rows[::-1] + invalid)
        self.assertEqual(n, 1)
        np.testing.assert_allclose(means, [1, 0.3, 0.3])
        with self.assertRaises(ValueError):
            compare(rows[:1])
