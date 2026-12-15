"""Opt-in export of bounded, allowlisted runtime facts. Never accept text logs."""

from collections import deque
from importlib.metadata import version, PackageNotFoundError
import json
import platform
import time

from .preferences import atomic_text

RELEASE = "1.0.0-rc.1"
EVENTS = frozenset(
    {
        "start",
        "pause",
        "resume",
        "stop",
        "camera_failure",
        "speech_warning",
        "preview_failure",
        "ready",
        "worker_exit",
        "analysis_failure",
    }
)


class Journal:
    def __init__(self):
        self.started = time.monotonic()
        self.events = deque(maxlen=120)
        self.frames = self.replaced = 0
        self.add("ready")

    def add(self, event):
        if event not in EVENTS:
            raise ValueError("Unsupported diagnostic code")
        self.events.append([round(time.monotonic() - self.started, 2), event])

    def finish(self, worker, error):
        self.frames += worker.processed
        self.replaced += worker.dropped
        self.add("camera_failure" if error else "stop")

    def report(self, worker=None):
        packages = {}
        for name in (
            "numpy",
            "opencv-contrib-python",
            "mediapipe",
            "Pillow",
            "scikit-learn",
            "pyttsx3",
        ):
            try:
                packages[name] = version(name)
            except PackageNotFoundError:
                packages[name] = None
        return dict(
            release=RELEASE,
            system=platform.system(),
            python=platform.python_version(),
            packages=packages,
            processed=int(self.frames + (worker.processed if worker else 0)),
            replaced=int(self.replaced + (worker.dropped if worker else 0)),
            events=list(self.events),
        )

    def export(self, path, worker=None):
        atomic_text(path, json.dumps(self.report(worker), indent=2, allow_nan=False))
