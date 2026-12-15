"""Controlled coordinates, not participant examples."""

from dataclasses import replace
import unittest

from fixtures_hybrid import hand
from gesture.vocabulary import registry, Entry, REGISTRY, ACTIVE
from gesture.engine import Engine
from gesture.quality import Reliability, candidate


class RegistryTests(unittest.TestCase):
    def test_manifest(self):
        custom = Entry(
            "mine",
            "My pose",
            "Show my pose",
            "personal",
            False,
            side="Right",
            status="personal",
        )
        manifest = registry([custom])
        self.assertEqual(manifest["schema"], "gesture.registry/2")
        self.assertEqual(len(manifest["entries"]), 20)
        self.assertTrue(custom.accepts([hand()]))
        self.assertFalse(custom.accepts([hand(side="Left")]))
        self.assertEqual([e.label for e in REGISTRY if e.enabled], list(ACTIVE))
        with self.assertRaises(ValueError):
            registry([REGISTRY[0]])
        with self.assertRaises(ValueError):
            replace(custom, enabled=True, hands=2)

    def test_three_never_speaks(self):
        e = Engine(diagnostics=True)
        for i in range(10):
            result = e.update([hand(3)], 100 * i)
            self.assertEqual(result.diagnostics["candidate_pose"], "Three")
            self.assertIsNone(result.event)

    def test_direction(self):
        h = hand(1)
        for sign, name in [(1, "Point right"), (-1, "Point left")]:
            image = h.image.copy()
            image[6:9, :2] = image[5, :2] + [(sign * x, 0) for x in (0.1, 0.16, 0.22)]
            sample = replace(h, image=image)
            self.assertEqual(candidate(sample, sample.views().image3d), name)

    def test_trajectories_and_risk(self):
        quality = Reliability()
        h = hand()
        self.assertTrue(quality.measure(h, h.views(), 0).usable)
        moved = replace(h, image=h.image + (0.1, 0, 0))
        self.assertGreater(quality.measure(moved, moved.views(), 30).speed, 5)
        self.assertEqual(quality.measure(moved, moved.views(), 500).speed, 0)
        mismatch = replace(h, world=hand(0).world)
        normal, strict = Engine(), Engine(strict=True)
        self.assertEqual(normal.update([mismatch], 0).decision.label, "Open Palm")
        self.assertEqual(strict.update([mismatch], 0).decision.label, "Unknown")
        for i in range(10):
            self.assertIsNone(strict.update([replace(h, world=None)], 100 * i).event)
