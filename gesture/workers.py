"""Camera and local speech run outside Tk's event loop."""

from collections import deque
from contextlib import closing
from queue import Empty, SimpleQueue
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
                        update = self.engine.update(frame.hands, frame.time_ms)
                        times.append(frame.time_ms)
                        fps = 1000 * (len(times) - 1) / max(1, times[-1] - times[0])
                        self.latest = frame, update, fps
                        if update.event:
                            self.events.put(("event", epoch, update.event))
        except Exception as error:
            self.events.put(("error", self.epoch, str(error) or "Camera ended"))


class Voice(Thread):
    """The backend starts a fresh OS speech process for each utterance."""

    def __init__(self):
        super().__init__(daemon=True)
        self.requests = SimpleQueue()
        self.errors = SimpleQueue()
        self.start()

    def speak(self, phrase):
        self.requests.put(phrase)

    def stop(self):
        self.requests.put("")

    def close(self):
        self.requests.put(None)

    def run(self):
        backend = None
        try:
            while True:
                try:
                    message = self.requests.get(timeout=0.1)
                    # An edit, mute or close supersedes any queued utterance.
                    while not self.requests.empty() and message is not None:
                        message = self.requests.get_nowait()
                except Empty:
                    if backend and backend.process:
                        backend.check()
                        if backend.command is None:
                            self.errors.put("Speech failed. Text remains active.")
                            backend = None
                    continue
                if message is None:
                    return
                if not message:
                    if backend:
                        backend.stop()
                    continue
                if backend is None:
                    backend = Speech(True)
                backend.speak(message)
                if not backend.command:
                    self.errors.put("Speech unavailable. Text remains active.")
                    backend = None
        except Exception as error:
            self.errors.put(str(error))
        finally:
            if backend:
                backend.stop()
