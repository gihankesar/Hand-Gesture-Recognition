"""One time-ordered stream of communication decisions, independent of Tk."""

from dataclasses import dataclass
from time import perf_counter_ns

from .communication import Confirmation, Transcript
from .decisions import Decision, decide, guard_palm, reject
from .rules import GESTURES, NO_HAND, UNKNOWN
from .views import MODES


@dataclass(frozen=True)
class Update:
    decision: Decision
    status: str
    event: str | None
    progress: float
    geometry: str
    elapsed_ms: float


class Engine:
    """Require three consistent observations, then an uninterrupted hold."""

    def __init__(
        self, model=None, mode="image3d", hold_ms=500, release_ms=350, adaptive=None
    ):
        if mode not in (*MODES, "auto"):
            raise ValueError("Invalid geometry")
        if model is not None and adaptive is not None:
            raise ValueError("Choose one model")
        self.model = model
        self.adaptive = adaptive
        self.mode = mode
        self.gate = Confirmation(hold_ms, release_ms)
        self.interrupt()

    def interrupt(self):
        self.gate.interrupt()
        self.interrupt_stability()

    def update(self, hands, now):
        start = perf_counter_ns()
        geometry = "—"
        if (
            self.gate.last_time is not None
            and now - self.gate.last_time > self.gate.max_gap_ms
        ):
            self.interrupt()
        if len(hands) != 1:
            self.interrupt_stability()
            d = (
                reject("Show one hand")
                if hands
                else Decision(NO_HAND, "Waiting for hand")
            )
            labels = [UNKNOWN] * len(hands)
        else:
            views = hands[0].views()
            mode = views.select(self.mode)
            geometry = f"{views.handedness} · {mode or 'invalid'}"
            if mode:
                geometry += f" · {getattr(views, mode).local.palm_orientation:.0f}°"
                if mode != self.mode and self.mode != "auto":
                    geometry += " fallback"
            d = decide(
                views,
                self.model,
                "agreement" if self.model is not None else "rules",
                self.mode,
            )
            d = guard_palm(d, views, self.adaptive)
            key = (views.handedness, mode, d.label)
            if d.label not in GESTURES or key != self.previous:
                self.interrupt()
            if d.label in GESTURES:
                self.count += 1
                self.previous = key
            labels = [d.label if self.count >= 3 else UNKNOWN]
        event = self.gate.update(labels, now)
        status = self.gate.status
        progress = 0.0
        if self.gate.latched:
            progress = 1.0
        elif len(hands) == 1:
            if d.label == UNKNOWN:
                status = "Uncertain · " + d.reason
            elif self.count < 3:
                status = "Checking pose…"
            else:
                progress = min(1.0, (now - self.gate.since) / self.gate.hold_ms)
        return Update(
            d, status, event, progress, geometry, (perf_counter_ns() - start) / 1e6
        )

    def interrupt_stability(self):
        # Repeated empty frames must accumulate release evidence in the gate.
        self.previous = None
        self.count = 0


class Output:
    """Only confirmed events may append text or request speech."""

    def __init__(self, phrases, speech):
        self.transcript = Transcript(phrases)
        self.speech = speech
        self.enabled = False

    def confirm(self, event):
        if event not in GESTURES:
            return None
        phrase = self.transcript.confirm(event)
        if self.enabled:
            self.speech.speak(phrase)
        return phrase

    def set_voice(self, enabled):
        self.enabled = enabled
        if not enabled:
            self.speech.stop()

    def undo(self):
        self.speech.stop()
        self.transcript.undo()

    def clear(self):
        self.speech.stop()
        self.transcript.clear()
