"""Camera and local speech run outside Tk's event loop."""

from collections import deque
from contextlib import closing
from queue import Empty, SimpleQueue, Queue, Full
from time import perf_counter
import sys
from pathlib import Path
from threading import Event, Lock, Thread

from .camera import frames
from .interface import Speech


class CameraWorker(Thread):
    """Drop superseded previews while preserving every confirmed event."""

    def __init__(self, index, engine):
        super().__init__(daemon=True)
        self.index = index
        self.engine = engine
        self.events = SimpleQueue()
        self.stop_event = Event()
        self.lock = Lock()
        self.paused = False
        self.epoch = 0
        self.last_epoch = None
        self.latest = None
        self.dropped = 0
        self.processed = 0
        self.on_frame = None

    def pause(self, paused):
        with self.lock:
            self.paused = paused
            self.epoch += 1
            self.latest = None

    def take(self):
        with self.lock:
            current, self.latest = self.latest, None
            return current

    def run(self):
        times = deque(maxlen=30)
        try:
            with closing(frames(self.index)) as stream:
                while not self.stop_event.is_set():
                    with self.lock:
                        epoch, paused = self.epoch, self.paused
                    if paused:
                        self.stop_event.wait(0.04)
                        continue
                    frame = next(stream)
                    with self.lock:
                        if self.stop_event.is_set() or epoch != self.epoch:
                            continue
                        if self.last_epoch != epoch:
                            self.engine.interrupt()
                            times.clear()
                            self.last_epoch = epoch
                    latch = self.engine.gate.latched
                    update = self.engine.update(frame.hands, frame.time_ms)
                    with self.lock:
                        if self.stop_event.is_set() or epoch != self.epoch:
                            self.engine.gate.latched = latch
                            self.engine.interrupt()
                            continue
                        self.processed += 1
                        if self.latest is not None:
                            self.dropped += 1
                        if self.on_frame is not None:
                            self.on_frame(frame, update)
                        times.append(frame.time_ms)
                        fps = 1000 * (len(times) - 1) / max(1, times[-1] - times[0])
                        self.latest = frame, update, fps
                        if update.event:
                            self.events.put(("event", epoch, update.event))
        except Exception as error:
            self.events.put(("error", self.epoch, str(error) or "Camera ended"))


class Voice(Thread):
    """FIFO of confirmed phrases. Edits explicitly cancel active and pending audio."""

    def __init__(self):
        super().__init__(daemon=True)
        self.requests = Queue(8)
        self.errors = SimpleQueue()
        self.cancel = Event()
        self.closing = Event()
        self.generation = 0
        self.volume = 100
        self.language = ""
        self.dispatch_ms = None
        self.wait_ms = None
        self.playback_ms = None
        self.start()

    def speak(self, phrase):
        if self.closing.is_set() or not self.is_alive():
            self.errors.put(
                "Speech stopped. Restart the application to retry. Text is active."
            )
            return
        try:
            self.requests.put_nowait((self.generation, perf_counter(), phrase))
        except Full:
            self.errors.put(
                "Speech is falling behind. All messages remain in the transcript."
            )

    def stop(self):
        self.generation += 1
        while True:
            try:
                self.requests.get_nowait()
            except Empty:
                break
        self.cancel.set()

    def close(self):
        self.closing.set()
        self.stop()

    def _volume(self, backend, original):
        if sys.platform == "win32" and "pyttsx3" in original[-1]:
            # Each utterance uses a fresh SAPI engine, also in a frozen build.
            backend.command = (
                [sys.executable, "--sapi-child", str(self.volume)]
                if getattr(sys, "frozen", False)
                else [sys.executable, "-m", "gesture.sapi", str(self.volume)]
            )
            if self.language:
                backend.command.append(self.language)
        elif Path(original[0]).stem in ("espeak", "espeak-ng"):
            backend.command = [*original, "-a", str(self.volume)]
            if self.language:
                backend.command.extend(["-v", self.language])

    def run(self):
        backend = None
        started = None
        try:
            while not self.closing.is_set():
                if self.cancel.is_set():
                    if backend:
                        backend.stop()
                    self.cancel.clear()
                if backend and backend.process is not None:
                    backend.check()
                    if backend.process is not None:
                        if perf_counter() - started > 60:
                            backend.stop()
                            self.errors.put("Speech timed out. Text remains available.")
                        self.cancel.wait(0.025)
                        continue
                    self.playback_ms = (perf_counter() - started) * 1000
                    if not backend.command:
                        self.errors.put("Speech failed. Text remains available.")
                        backend = None
                try:
                    generation, queued, phrase = self.requests.get(timeout=0.04)
                except Empty:
                    continue
                if self.closing.is_set():
                    break
                if generation != self.generation:
                    continue
                if self.cancel.is_set():
                    self.cancel.clear()
                if generation != self.generation or self.closing.is_set():
                    continue
                if backend is None:
                    backend = Speech(True)
                    original = backend.command
                if original:
                    self._volume(backend, original)
                started = perf_counter()
                self.wait_ms = (started - queued) * 1000
                if generation != self.generation or self.closing.is_set():
                    continue
                backend.speak(phrase)
                self.dispatch_ms = (perf_counter() - started) * 1000
                if not backend.command:
                    self.errors.put("Speech unavailable. Text remains active.")
                    backend = None
        except Exception:
            self.errors.put(
                "Speech interrupted. Restart the application to retry. Text is active."
            )
        finally:
            if backend:
                backend.stop()
