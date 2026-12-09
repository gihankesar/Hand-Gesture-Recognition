"""Experimental temporal filter for the two-class adaptive score."""
from collections import deque
from math import exp, isfinite

class TemporalClassifier:
    def __init__(self):
        self.reset()

    def reset(self):
        self.history = deque()
        self.memory = None
        self.last = None

    def update(self, now_ms, score, orientation, thumb_angle, thumb_gap):
        """Return filtered score; reset on missing hand or invalid input.

        thumb_angle: reference angle in degrees; thumb_gap: normalized palm gap.
        Call only for the two-class adaptive branch, reset otherwise.
        """
        values = (now_ms, score, orientation, thumb_angle, thumb_gap)
        if any(v is None or not isfinite(v) for v in values) or not -1 <= score <= 1 or not 0 <= orientation <= 90:
            self.reset()
            return None
        if self.last is not None and (now_ms <= self.last or now_ms-self.last > 250):
            self.reset()
        if self.memory is None:
            self.memory = score
        else:
            while len(self.history)>1 and self.history[1][0] <= now_ms-250:
                self.history.popleft()
            t, a, b, g = self.history[0]
            # Experimental change evidence, not a verified motion detector.
            change = (now_ms-t >= 150 and abs(orientation-a)<=8
                      and abs(thumb_angle-b)>=15 and abs(thumb_gap-g)>=0.12)
            trust = max(0., min(1., (orientation-25)/40))
            tau = 100 + 1100*trust
            if change:
                tau = 80
            alpha = 1-exp(-(now_ms-self.last)/tau)
            self.memory += alpha*(score-self.memory)
        self.history.append((now_ms,orientation,thumb_angle,thumb_gap))
        self.last = now_ms
        return self.memory

    def classify(self, margin=0.05):
        if not 0 <= margin < 1:
            raise ValueError('Invalid margin')
        s = self.memory
        return 'Unknown' if s is None or abs(s)<=margin else 'Open Palm' if s>0 else 'Four Fingers'
