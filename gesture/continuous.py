"""Transition-aware dwell confirmation for the experimental products."""

import math

from .communication import Confirmation
from .rules import GESTURES, NO_HAND, UNKNOWN


class ContinuousConfirmation(Confirmation):
    """Remember the last emitted pose across ambiguity, stalls and pauses.

    A different pose has its own full dwell. Only sustained observed absence
    clears the repeat guard. No label history can substitute for a new hold.
    """

    supported = frozenset(GESTURES)

    def update(self, labels, now_ms):
        if not math.isfinite(now_ms) or (
            self.last_time is not None and now_ms < self.last_time
        ):
            raise ValueError("Observation time must be finite and non-decreasing")
        if self.last_time is not None and now_ms - self.last_time > self.max_gap_ms:
            self.interrupt()
        self.last_time = now_ms
        label = labels[0] if len(labels) == 1 else UNKNOWN
        if not labels:
            label = NO_HAND
        elif label not in self.supported:
            label = UNKNOWN
        if label != self.candidate:
            self.candidate, self.since = label, now_ms
        elapsed = now_ms - self.since
        if label == NO_HAND:
            if elapsed >= self.release_ms:
                self.latched = None
            self.status = (
                "Keep your hand down to repeat"
                if self.latched
                else "Ready for a gesture"
            )
        elif len(labels) > 1:
            self.status = "Show just one hand"
        elif label == UNKNOWN:
            self.status = "Keep your whole hand in view and hold still"
        elif label == self.latched:
            self.status = "Confirmed. Change pose or lower your hand to repeat."
        elif elapsed < self.hold_ms:
            self.status = "Hold this pose a little longer"
        else:
            self.latched = label
            self.status = "Confirmed. Change pose or lower your hand to repeat."
            return label
        return None

    @property
    def progress(self):
        if self.candidate not in self.supported:
            return 0.0
        if self.candidate == self.latched:
            return 1.0
        return min(1.0, (self.last_time - self.since) / self.hold_ms)
