import csv
import gc
import os
from pathlib import Path
from queue import SimpleQueue
import sys
import tempfile
from types import SimpleNamespace
import unittest
import time
from unittest.mock import patch

import numpy as np

from fixtures_hybrid import hand
from gesture.calibration import Calibration
from gesture.camera import Frame
from gesture.communication import DEFAULT_PHRASES
from gesture.engine import Engine
from gesture.preferences import Preferences
from gesture.vocabulary import ACTIVE, SHORTCUTS


class SettingsTests(unittest.TestCase):
    def test_roundtrip_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prefs.json"
            self.assertEqual(Preferences.read(path), (Preferences(), ""))
            prefs = Preferences(2, True, 20, {**DEFAULT_PHRASES, "Fist": "Wait"})
            prefs.save(path)
            self.assertEqual(Preferences.read(path), (prefs, ""))
            path.write_text('{"camera": -1}')
            defaults, warning = Preferences.read(path)
            self.assertTrue(warning)
            self.assertEqual(defaults, Preferences())
            self.assertEqual(len(SHORTCUTS), 20)
            self.assertEqual(set(ACTIVE), set(prefs.phrases))
            with self.assertRaises(ValueError):
                Preferences(phrases={**prefs.phrases, "Unknown": "No"})

    def test_profile(self):
        engine = Engine()
        profile = Calibration("auto", 620, 320)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calibration.json"
            profile.save(path)
            Calibration.read(path).apply(engine)
            self.assertEqual(Calibration.current(engine), profile)
            path.write_text('{"version": 2}')
            with self.assertRaises(ValueError):
                Calibration.read(path)
            with self.assertRaises(ValueError):
                Calibration(hold_ms=0)


@unittest.skipIf(
    sys.platform.startswith("linux") and not os.environ.get("DISPLAY"),
    "Tk needs a display",
)
class DesktopTests(unittest.TestCase):
    def tearDown(self):
        self.app.close()
        self.app.mainloop()
        self.app = None
        gc.collect()

    def test_practice_isolation(self):
        from gui_hybrid import App

        app = self.app = App(Engine(), "Rules", DEFAULT_PHRASES, dark=True)
        app.geometry("820x600")
        app.update()
        self.assertFalse(app.engine.diagnostics)
        app.practice_button.invoke()
        app.receive("Open Palm")
        self.assertFalse(app.output.transcript.messages)
        self.assertEqual(app.caption["text"], "Well done!")
        app.next_pose()
        app.practice_button.invoke()
        app.receive("Open Palm")
        self.assertEqual(app.caption["text"], "Hello.")

    def test_live_analysis_and_export(self):
        from desktop.studio import Studio

        app = self.app = Studio(Engine(), "Rules", DEFAULT_PHRASES)
        app.geometry("1010x650")
        app.update()
        self.assertTrue(app.engine.diagnostics)
        app.toggle_record()
        app.indices.set(True)
        frame = Frame(np.zeros((480, 640, 3), dtype=np.uint8), [hand()], 40, 14)
        result = app.engine.update(frame.hands, 40)
        app.worker = SimpleNamespace(processed=3, dropped=1, events=SimpleQueue())
        try:
            app.render(frame, result, 25)
        finally:
            app.worker = None
        text = app.readout.get("1.0", "end")
        for key in ("image3d", "world3d", "Normal", "PIP", "Rule", "Candidate"):
            self.assertIn(key, text)
        app.update_performance(app.monitor.rows[-1])
        self.assertEqual(len(app.table.get_children()), 8)
        self.assertEqual(app.profile(), Calibration.current(app.engine))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.csv"
            app.monitor.export(path, app.monitor.rows)
            with path.open() as file:
                row = next(csv.DictReader(file))
                self.assertEqual(row["dropped_previews"], "1")
                self.assertNotIn("hands", row)

    def test_session_ui(self):
        from desktop.studio import Studio

        app = self.app = Studio(Engine(), "Rules", DEFAULT_PHRASES)
        data = app.dataset
        app.book.select(data.tab)
        app.update()

        def wait():
            deadline = time.monotonic() + 4
            while data.busy and time.monotonic() < deadline:
                app.update()
                time.sleep(0.01)
            self.assertFalse(data.busy)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("desktop.dataset.private_dir", return_value=Path(tmp)),
        ):
            for field in data.fields[:2]:
                field.insert(0, "anon")
            data.open()
            wait()
            self.assertEqual(data.guide.index, 0)
            data.last = (time.monotonic(), [hand()])
            app.worker = SimpleNamespace(paused=False)
            try:
                data.capture()
            finally:
                app.worker = None
            wait()
            self.assertEqual(data.guide.index, 1)
            data.open()
            wait()
            self.assertEqual(data.guide.index, 1)
            data.undo()
            wait()
            self.assertEqual(data.guide.index, 0)

    def test_pause_and_stop_preserve_committed_text_silently(self):
        from gui_hybrid import App
        from gesture.workers import CameraWorker

        app = self.app = App(Engine(), "Rules", DEFAULT_PHRASES)
        app.update()
        app.worker = worker = CameraWorker(0, app.engine)
        app.output.enabled = True
        with patch.object(app.output.speech, "speak") as speak:
            worker.events.put(("event", worker.epoch, "Fist"))
            app.pause()
            app.pause()
            worker.events.put(("event", worker.epoch, "Point"))
            app.stop()
            self.assertEqual(
                app.output.transcript.messages, ["Please wait.", "Look there."]
            )
            speak.assert_not_called()

    def test_composition_does_not_send_until_committed(self):
        from gui_hybrid import App

        app = self.app = App(Engine(), "Rules", DEFAULT_PHRASES)
        app.geometry("820x600")
        app.update()
        app.toggle_board()
        app.large_text()
        app.update()
        app.output.enabled = True
        with patch.object(app.output.speech, "speak") as speak:
            app.receive("Fist")
            app.receive("Point")
            app.board.undo()
            self.assertEqual(app.board.value(), "Please wait.")
            app.board.append("Gracias.")
            app.toggle_board()
            app.toggle_board()
            speak.assert_not_called()
            self.assertEqual(app.output.transcript.messages, [])
            app.board.send()
            speak.assert_called_once_with("Please wait. Gracias.")
            self.assertEqual(app.caption["text"], "Please wait. Gracias.")
            self.assertEqual(app.board.value(), "")
            app.board.append("not sent")
            app.board.cancel()
            app.board.send()
            self.assertEqual(len(app.output.transcript.messages), 1)
            app.board.category.set("Frequent")
            app.board.reload()
            self.assertEqual(app.board.picker.get(), "Please wait. Gracias.")


class LanguageTests(unittest.TestCase):
    def test_offline_voice(self):
        from gesture.sapi import choose

        voices = [
            SimpleNamespace(id="a", languages=[b"\x05en_US"]),
            SimpleNamespace(id="b", languages=["ta-IN"]),
        ]
        self.assertEqual(choose(voices, "en"), "a")
        self.assertEqual(choose(voices, "ta-IN"), "b")
        with self.assertRaises(ValueError):
            choose(voices, "es")
        with self.assertRaises(ValueError):
            Preferences(language="../bad")

    def test_custom_board(self):
        from desktop.board import load_cards

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "board.json"
            path.write_text('["ආයුබෝවන්","வணக்கம்"]', encoding="utf8")
            self.assertEqual(load_cards(path)[1], "வணக்கம்")
            path.write_text("[null]")
            with self.assertRaises(ValueError):
                load_cards(path)
