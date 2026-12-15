from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import gc
import importlib.util
import os
import sys
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
from fixtures_hybrid import hand
from gesture.camera import Frame
from gesture.communication import DEFAULT_PHRASES
from gesture.engine import Engine, Output
from gesture.support import Journal
from gesture.workers import Voice


class Hardening(unittest.TestCase):
    def test_report_whitelist(self):
        journal = Journal()
        for _ in range(140):
            journal.add("pause")
        worker = SimpleNamespace(
            processed=99, dropped=8, phrases=["Private"], hands=[hand()]
        )
        journal.finish(worker, "camera error containing private path")
        self.assertEqual(len(journal.events), 120)
        self.assertEqual(journal.report()["processed"], 99)
        with self.assertRaises(ValueError):
            journal.add("Private")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "support.json"
            journal.export(path, worker)
            data = path.read_text().lower()
            for word in ("private", "hands", "phrases", "landmarks"):
                self.assertNotIn(word, data)

    def test_backlog_retains_text(self):
        started, release = Event(), Event()
        backend = Mock(command=["test"], process=None)

        def blocked(phrase):
            started.set()
            release.wait(2)

        backend.speak.side_effect = blocked
        with patch("gesture.workers.Speech", return_value=backend):
            voice = Voice()
            try:
                output = Output(DEFAULT_PHRASES, voice)
                output.set_voice(True)
                output.confirm("Point")
                self.assertTrue(started.wait(1))
                for _ in range(9):
                    output.confirm("Fist")
                self.assertEqual(len(output.transcript.messages), 10)
                self.assertEqual(voice.requests.qsize(), 8)
                self.assertIn("falling behind", voice.errors.get_nowait())
                output.set_voice(False)
                self.assertTrue(voice.requests.empty())
            finally:
                release.set()
                voice.close()
                voice.join(2)
            self.assertFalse(voice.is_alive())

    @unittest.skipUnless(
        importlib.util.find_spec("sklearn"), "Experimental dependencies"
    )
    def test_partial_model_cleanup(self):
        from gesture.learning import train, Settings, save_model
        from test_learning import samples

        model = train(samples(), Settings())
        with (
            TemporaryDirectory() as tmp,
            patch("gesture.learning.joblib.dump", side_effect=OSError),
        ):
            path = Path(tmp) / "partial.joblib"
            with self.assertRaises(OSError):
                save_model(model, path)
            self.assertFalse(path.exists())

    @unittest.skipUnless(
        importlib.util.find_spec("psutil"), "Experimental dependencies"
    )
    def test_soak(self):
        from benchmark_stream import soak

        rows = [(i * 100, [hand()] if i < 10 else []) for i in range(15)]
        result = soak(Engine(), rows, 20)
        self.assertEqual(result["events_per_cycle_range"], [1, 1])
        self.assertEqual(result["events_without_single_hand"], 0)


@unittest.skipIf(
    sys.platform.startswith("linux") and not os.environ.get("DISPLAY"),
    "Tk requires display",
)
class Recovery(unittest.TestCase):
    def test_worker_restart_and_release(self):
        from gui_hybrid import App

        app = App(Engine(), "Rules", DEFAULT_PHRASES)

        def wait():
            until = time.monotonic() + 3
            while app.worker is not None and time.monotonic() < until:
                app.update()
                time.sleep(0.005)
            self.assertIsNone(app.worker)

        def stream(index):
            tick = 0
            while True:
                yield Frame(np.zeros((120, 160, 3), dtype=np.uint8), [], tick, 0)
                tick += 40
                time.sleep(0.003)

        try:
            app.update()
            with patch("gesture.workers.CameraWorker.run", return_value=None):
                app.start()
                wait()
                self.assertIn("unexpectedly", app.status["text"])
            with patch("gesture.workers.frames", stream):
                for i in range(10):
                    app.start()
                    app.update()
                    app.pause()
                    app.pause()
                    app.stop()
                    wait()
                self.assertFalse(app.error)
                self.assertEqual(app.start_button["state"], "normal")
        finally:
            app.close()
            app.mainloop()
            app = None
            gc.collect()
