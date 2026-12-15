"""One time-ordered stream of communication decisions, independent of Tk."""

from __future__ import annotations
from typing import TYPE_CHECKING
from dataclasses import dataclass
from time import perf_counter_ns

from .communication import Transcript
from .continuous import ContinuousConfirmation
from .decisions import Decision, decide, guard_palm, reject
from .quality import Reliability, candidate
from .rules import GESTURES, NO_HAND, UNKNOWN, Thresholds, classify
from .views import MODES

if TYPE_CHECKING:
    from .streams import Observation


@dataclass(frozen=True)
class Update:
    decision: Decision
    status: str
    event: str | None
    progress: float
    geometry: str
    elapsed_ms: float
    geometry_ms: float = 0
    classifier_ms: float = 0
    temporal_ms: float = 0
    candidate: str | None = None
    confirmed: str | None = None
    diagnostics: dict | None = None
    observation: Observation | None = None


class Engine:
    """Require three consistent observations, then an uninterrupted hold."""

    def __init__(
        self,
        model=None,
        mode="image3d",
        hold_ms=450,
        release_ms=350,
        adaptive=None,
        *,
        limits=Thresholds(),
        switch_deg=45,
        diagnostics=False,
        strict=False,
        streams=None,
    ):
        if mode not in (*MODES, "auto"):
            raise ValueError("Invalid geometry")
        if model is not None and adaptive is not None:
            raise ValueError("Choose one model")
        if not 0 <= switch_deg <= 90:
            raise ValueError("Switch angle must be between 0 and 90")
        self.limits = limits
        self.switch_deg = switch_deg
        self.diagnostics = diagnostics
        self.strict = strict
        self.personal = None
        self.streams = streams
        self.reliability = Reliability()
        self.model = model
        self.adaptive = adaptive
        self.mode = mode
        self.gate = ContinuousConfirmation(hold_ms, release_ms)
        self.interrupt()

    def set_personal(self, model):
        """Switch while stopped. Always give built-in rules precedence."""
        self.interrupt()
        self.personal = model
        self.gate.supported = frozenset(GESTURES).union(model.meanings if model else ())
        if self.gate.latched not in self.gate.supported:
            self.gate.latched = None

    def phrases(self, base):
        return {**base, **(self.personal.meanings if self.personal else {})}

    def interrupt(self):
        self.reliability.reset()
        if self.streams:
            self.streams.reset()
        self.gate.interrupt()
        self.interrupt_stability()

    def update(self, hands, now):
        start = perf_counter_ns()
        geometry = "—"
        trace = {} if self.diagnostics else None
        measured = classified = start
        observation = None
        if (
            self.gate.last_time is not None
            and now - self.gate.last_time > self.gate.max_gap_ms
        ):
            self.interrupt()
        if len(hands) != 1:
            self.reliability.reset()
            self.interrupt_stability()
            if self.streams:
                observation = self.streams.update(hands, now)
            d = (
                reject("Show one hand")
                if hands
                else Decision(NO_HAND, "Waiting for hand")
            )
            labels = [UNKNOWN] * len(hands)
        else:
            fast = (
                self.mode == "image3d"
                and not self.diagnostics
                and not self.strict
                and self.personal is None
                and self.model is None
            )
            views = hands[0].views(image_first_only=fast)
            mode = views.select(self.mode, self.switch_deg)
            geometry = f"{views.handedness} · {mode or 'invalid'}"
            if mode:
                geometry += f" · {getattr(views, mode).local.palm_orientation:.0f}°"
                if mode != self.mode and self.mode != "auto":
                    geometry += " fallback"
            quality = (
                self.reliability.measure(hands[0], views, now)
                if self.strict or self.diagnostics or self.personal
                else None
            )
            if self.streams:
                observation = self.streams.update(hands, now, views)
            measured = perf_counter_ns()
            d = decide(
                views,
                self.model,
                "agreement" if self.model is not None else "rules",
                self.mode,
                limits=self.limits,
                switch_deg=self.switch_deg,
                trace=trace,
            )
            d = guard_palm(d, views, self.adaptive)
            if trace is not None:
                trace["quality"] = quality
                trace["candidate_pose"] = candidate(hands[0], views.image3d)
                trace["views"] = views
                trace["rules"] = {
                    m: classify(getattr(views, m).features, self.limits) for m in MODES
                }
                if self.adaptive and trace.get("rule") == "Open Palm":
                    trace["thumb"] = d.score
                    trace["margin"] = self.adaptive.margin
                elif self.model is not None:
                    trace["margin"] = self.model.settings.margin
            if (
                self.personal
                and d.label == UNKNOWN
                and quality.usable
                and not d.conflict
                and mode
                and classify(getattr(views, mode).features, self.limits) == UNKNOWN
            ):
                d = self.personal.predict(views)
                if trace is not None:
                    trace["personal"] = d
            if self.strict and not quality.usable:
                d = reject(
                    quality.warnings[0], d.score, quality.disagreement or d.conflict
                )
            if observation and observation.suppress_static:
                d = reject("Wait until the movement ends")
            classified = perf_counter_ns()
            key = (views.handedness, mode, d.label)
            if d.label not in self.gate.supported or key != self.previous:
                self.gate.interrupt()
                self.interrupt_stability()
            if d.label in self.gate.supported:
                self.count += 1
                self.previous = key
            labels = [d.label if self.count >= 3 else UNKNOWN]
        event = self.gate.update(labels, now)
        status = self.gate.status
        progress = self.gate.progress
        if len(hands) == 1 and d.label != UNKNOWN and self.count < 3:
            status = "Checking pose…"
        if len(hands) == 1 and self.strict and not quality.usable:
            status = (
                quality.warnings[0]
                if not quality.disagreement
                else "Face the camera and hold your hand still"
            )
        end = perf_counter_ns()
        return Update(
            d,
            status,
            event,
            progress,
            geometry,
            (end - start) / 1e6,
            (measured - start) / 1e6,
            (classified - measured) / 1e6,
            (end - classified) / 1e6,
            self.gate.candidate,
            self.gate.latched,
            trace,
            observation,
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
        if event in (UNKNOWN, NO_HAND) or event not in self.transcript.phrases:
            return None
        phrase = self.transcript.confirm(event)
        if self.enabled:
            self.speech.speak(phrase)
        return phrase

    def commit(self, text):
        """Explicit confirmation of a single user-authored composition."""
        if (
            not isinstance(text, str)
            or not text.strip()
            or not text.isprintable()
            or len(text) > 160
        ):
            raise ValueError("Enter a printable message of up to 160 characters")
        self.transcript.messages.append(text)
        if self.enabled:
            self.speech.speak(text)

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
