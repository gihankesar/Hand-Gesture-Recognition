"""Exercise real Tk controls with synthetic camera input under a display or Xvfb."""

import gc
import os
import sys
import time
import unittest
from unittest.mock import patch

import numpy as np

from fixtures_hybrid import hand
from gesture.camera import Frame
from gesture.communication import DEFAULT_PHRASES
from gesture.engine import Engine


@unittest.skipIf(
    sys.platform.startswith("linux") and not os.environ.get("DISPLAY"),
    "Tk needs a display or xvfb-run",
)
class GuiTests(unittest.TestCase):
    def setUp(self):
        from gui_hybrid import App

        self.app = App(Engine(hold_ms=100), "Rules only", DEFAULT_PHRASES, 1, True)
        self.app.geometry("820x600")
        self.app.update()

    def tearDown(self):
        self.app.close()
        self.app.mainloop()
        # Finalize this test's Tcl interpreter on its owning thread before
        # constructing the next root and starting any new camera workers.
        self.app = None
        gc.collect()

    def pump_until(self, predicate):
        deadline = time.monotonic() + 4
        while not predicate() and time.monotonic() < deadline:
            self.app.update()
            time.sleep(0.01)
        self.assertTrue(predicate())

    def test_controls_and_subtitle(self):
        def stream(index):
            if index != 1:
                raise RuntimeError("Unexpected camera")
            n = 0
            while True:
                yield Frame(
                    np.zeros((240, 320, 3), dtype=np.uint8), [hand()], n * 50, 4.0
                )
                time.sleep(0.01)
                n += 1

        app = self.app
        with patch("gesture.workers.frames", stream):
            app.start_button.invoke()
            self.pump_until(lambda: app.caption["text"] == "Hello.")
            self.assertIsNotNone(app.photo)
            self.assertIn("FPS", app.debug["text"])
            self.assertIn("Hello.", app.history.get("1.0", "end"))
            app.pause_button.invoke()
            self.assertTrue(app.worker.paused)
            self.assertIsNone(app.photo)
            app.undo_button.invoke()
            self.assertFalse(app.output.transcript.messages)
            app.pause_button.invoke()
            self.pump_until(lambda: app.photo is not None)
            self.assertFalse(app.output.transcript.messages)
            app.stop_button.invoke()
            self.pump_until(lambda: app.worker is None)
            self.assertFalse(app.voice.get())
            app.output.confirm("Point")
            app.refresh()
            app.clear_button.invoke()
            self.assertFalse(app.output.transcript.messages)

    def test_camera_error_and_long_caption(self):
        app = self.app
        with patch("gesture.workers.frames", side_effect=RuntimeError("Camera busy")):
            app.start()
            self.pump_until(lambda: app.worker is None)
        self.assertEqual(app.status["text"], "Camera busy")
        self.assertEqual(app.start_button["state"], "normal")
        app.output.transcript.messages.append("W" * 160)
        app.refresh()
        app.update()
        self.assertLessEqual(app.caption.winfo_reqheight(), app.caption.winfo_height())
        self.assertGreater(app.preview.winfo_height(), 100)
