from tempfile import TemporaryDirectory
from pathlib import Path
from threading import Event
import unittest

from fixtures_hybrid import hand
from test_motion import sweep
from gesture.inspection import inspect
from gesture.records import Guide
from gesture.motion import MotionGuide
from desktop.explorer import draw


class InspectionTests(unittest.TestCase):
    def test_correction_and_cancellation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.jsonl"
            guide = Guide(path, "A", "B", 1)
            guide.capture([hand()])
            guide.skip(640, 480)
            prior = path.read_bytes()
            session = inspect(path)
            self.assertEqual(len(session.steps), 1)
            target = Path(tmp) / "copy.jsonl"
            session.corrected(0, "Unknown", target)
            self.assertEqual(inspect(target).rows[0]["label"], "Unknown")
            self.assertEqual(prior, path.read_bytes())
            with self.assertRaises(ValueError):
                session.corrected(0, "Fist", path)
            stop = Event()
            stop.set()
            with self.assertRaisesRegex(ValueError, "cancelled"):
                inspect(path, stop)

    def test_rotation_playback_and_motion(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "motion.jsonl"
            guide = MotionGuide(path, "A", "B", 1)
            guide.capture(sweep(-1))
            session = inspect(path)
            self.assertEqual(len(session.steps), 6)
            frame = session.steps[-1]
            self.assertEqual(frame.label, "Sweep left")
            self.assertEqual(frame.elapsed, 250)

            def render(angle):
                return draw(
                    [frame.hand, hand()],
                    "world3d",
                    (angle, 20),
                    True,
                    frame.trace,
                    3,
                    ["Open Palm", "Unknown"],
                    session.distribution,
                )

            self.assertNotEqual(render(0).tobytes(), render(70).tobytes())
