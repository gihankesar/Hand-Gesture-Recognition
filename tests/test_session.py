from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from gesture.interface import Speech, load_phrases
from gesture.rules import Thresholds
from gesture.session import PracticeTrial, observe


class SessionTests(unittest.TestCase):
    def test_trial_requires_rest_target_and_deadline(self):
        trial = PracticeTrial(100, 500)
        trial.update(3200, ["Open Palm"], "Open Palm")
        self.assertFalse(trial.done)
        trial.update(3300, [], None)
        trial.update(3400, ["Point"], "Point")
        self.assertFalse(trial.done)
        self.assertIn("confirmed", trial.update(5000, ["Open Palm"], "Open Palm"))
        expired = PracticeTrial(0, 500)
        expired.update(3000, [], None)
        self.assertIn("timed out", expired.update(5000, ["Open Palm"], "Open Palm"))

    def test_observe_absent_and_missing_world(self):
        result = SimpleNamespace(hand_landmarks=[], hand_world_landmarks=[])
        self.assertEqual(observe(result, 640, 480, "2d", Thresholds()), [])
        result.hand_landmarks = [[SimpleNamespace(x=.5, y=.5, z=0)]*21]
        hands = observe(result, 640, 480, "world3d", Thresholds(), diagnostics=True)
        self.assertEqual(hands[0].label, "Unknown")
        self.assertEqual(set(hands[0].features), {"2d", "image3d", "world3d"})

    def test_custom_phrases(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "phrases.json"
            path.write_text('{"Point": "Water, please."}')
            self.assertEqual(load_phrases(path)["Point"], "Water, please.")
            for data in ["null", '{"Point": ""}', '{"Other": "No"}']:
                path.write_text(data)
                with self.assertRaises(ValueError):
                    load_phrases(path)


    def test_speech_fallback_keeps_text_available(self):
        with patch("shutil.which", return_value=None), \
                patch("gesture.interface.importlib.util.find_spec", return_value=None), \
                redirect_stderr(StringIO()) as output:
            speech = Speech(True)
            speech.speak("Hello.")
            self.assertIn("Text is active", output.getvalue())


    def test_windows_speech_backend(self):
        with patch("shutil.which", return_value=None), \
                patch("gesture.interface.sys.platform", "win32"), \
                patch("gesture.interface.importlib.util.find_spec", return_value=object()):
            speech = Speech(True)
        self.assertIn("pyttsx3.init()", speech.command[-1])
        with patch("gesture.interface.subprocess.Popen") as launch:
            speech.speak("Hello.")
            launch.assert_called_once()
            self.assertEqual(launch.call_args.args[0], speech.command)
            launch.return_value.stdin.__enter__.return_value.write.assert_called_once_with(b"Hello.\n")

    def test_speech_backend_error(self):
        with patch("shutil.which", return_value="/mock/espeak-ng"):
            speech = Speech(True)
        speech.process = Mock()
        speech.process.poll.return_value = 1
        with redirect_stderr(StringIO()) as output:
            speech.check()
        self.assertIsNone(speech.command)
        self.assertIn("status 1", output.getvalue())
