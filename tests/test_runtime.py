"""Offline checks for shared scheduling and optional instrumentation."""

import unittest
from dataclasses import replace
from unittest.mock import patch, Mock
import time

from fixtures_hybrid import hand
from gesture import views
from gesture.camera import camera_lease
from gesture.engine import Engine
from gesture.workers import Voice


class RuntimeTests(unittest.TestCase):
    def test_exclusive_camera_and_recovery(self):
        with camera_lease(), self.assertRaises(RuntimeError):
            with camera_lease():
                self.fail("A second owner was allowed")
        with camera_lease():
            pass

    def test_fast_and_studio_paths(self):
        customer, studio = Engine(), Engine(diagnostics=True)
        with patch("gesture.views.measure", wraps=views.measure) as measure:
            a = customer.update([hand()], 0)
            self.assertEqual(measure.call_count, 1)
            self.assertIsNone(a.diagnostics)
            b = studio.update([hand()], 0)
            self.assertEqual(measure.call_count, 3)
            self.assertEqual(a.decision, b.decision)
            self.assertEqual(b.diagnostics["rules"]["world3d"], "Open Palm")
            self.assertAlmostEqual(
                b.elapsed_ms, b.geometry_ms + b.classifier_ms + b.temporal_ms
            )
        fallback = customer.update([replace(hand(), image=None)], 50)
        self.assertIn("fallback", fallback.geometry)

    def test_fifo_speech(self):
        backend = Mock(command=["mock"], process=None)
        with patch("gesture.workers.Speech", return_value=backend):
            voice = Voice()
            try:
                for phrase in ("one", "two", "three"):
                    voice.speak(phrase)
                until = time.monotonic() + 2
                while backend.speak.call_count < 3 and time.monotonic() < until:
                    time.sleep(0.01)
                self.assertEqual(
                    [c.args[0] for c in backend.speak.call_args_list],
                    ["one", "two", "three"],
                )
            finally:
                voice.close()
                voice.join(2)
            self.assertFalse(voice.is_alive())
