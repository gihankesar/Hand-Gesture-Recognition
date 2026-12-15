"""Mocked devices, synthetic observations and real no-hand CPU inference."""

from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch, Mock

import cv2
import numpy as np

from fixtures_hybrid import hand
from gesture.camera import Frame
from gesture.engine import Engine
from gesture.workers import CameraWorker, Voice
import replay_hybrid


class WorkerTests(unittest.TestCase):
    def test_voice_worker_dispatch_and_cancel(self):
        sent, stopped = Event(), Event()
        backend = Mock(command=["test"], process=None)
        backend.speak.side_effect = lambda phrase: sent.set()
        backend.stop.side_effect = stopped.set
        with patch("gesture.workers.Speech", return_value=backend):
            voice = Voice()
            try:
                voice.speak("Hello")
                self.assertTrue(sent.wait(2))
                voice.stop()
                self.assertTrue(stopped.wait(2))
            finally:
                voice.close()
                voice.join(2)
        self.assertFalse(voice.is_alive())

    def test_events_survive_dropped_previews(self):
        def stream(index):
            self.assertEqual(index, 1)
            for n in range(7):
                yield Frame(None, [hand()], n * 100, 0)
            raise RuntimeError("Disconnected")

        worker = CameraWorker(1, Engine(hold_ms=100))
        with patch("gesture.workers.frames", stream):
            worker.start()
            worker.join(2)
        self.assertEqual(worker.take()[0].time_ms, 600)
        self.assertIsNone(worker.take())
        self.assertEqual(worker.events.get_nowait(), ("event", 0, "Open Palm"))
        self.assertEqual(worker.events.get_nowait(), ("error", 0, "Disconnected"))

    def test_pause_discards_inflight(self):
        worker = CameraWorker(0, Engine(hold_ms=100))

        def stream(index):
            worker.pause(True)
            worker.pause(False)
            for n in range(4):
                yield Frame(None, [hand()], n * 100, 0)
            worker.stop_event.set()

        with patch("gesture.workers.frames", stream):
            worker.run()
        self.assertIsNone(worker.take()[1].event)
        self.assertIsNone(worker.engine.gate.latched)

    def test_experimental_replay(self):
        with TemporaryDirectory() as folder:
            path = str(Path(folder) / "empty.avi")
            writer = cv2.VideoWriter(
                path, cv2.VideoWriter_fourcc(*"MJPG"), 20, (160, 120)
            )
            self.assertTrue(writer.isOpened())
            for _ in range(5):
                writer.write(np.zeros((120, 160, 3), np.uint8))
            writer.release()
            stdout = StringIO()
            with redirect_stdout(stdout), redirect_stderr(StringIO()):
                replay_hybrid.main([path])
            rows = [json.loads(line) for line in stdout.getvalue().splitlines()]
            self.assertEqual([r["time_ms"] for r in rows], [0, 50, 100, 150, 200])
            self.assertTrue(
                all(r["label"] == "No hand" and r["phrase"] is None for r in rows)
            )
