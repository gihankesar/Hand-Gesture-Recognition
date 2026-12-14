"""Optional bounded motion features shared by Studio, replay and the SDK."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .motion import MAX_FRAMES, MAX_GAP
from .rules import UNKNOWN


def signature(path, ticks, tilts):
    """Time-aware features, independent of frame count and starting location."""
    path = np.asarray(path, float)
    t = np.asarray(ticks, float) / 1000
    tilt = np.asarray(tilts, float)
    if (
        path.shape != (len(t), 2)
        or tilt.shape != t.shape
        or not 3 <= len(t) <= MAX_FRAMES
        or not all(np.isfinite(a).all() for a in (path, t, tilt))
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Expected finite path, tilt and increasing timestamps")
    path = path - path[0]
    v = np.diff(path, axis=0) / np.diff(t)[:, None]
    a = np.diff(v, axis=0) / ((t[2:] - t[:-2]) * 0.5)[:, None]
    speed = np.linalg.norm(v, axis=1)
    acceleration = np.linalg.norm(a, axis=1)
    return np.array(
        [
            *path[-1],
            *np.ptp(path, axis=0),
            np.linalg.norm(np.diff(path, axis=0), axis=1).sum(),
            t[-1] - t[0],
            *v.mean(axis=0),
            np.mean(speed),
            np.percentile(speed, 90),
            np.median(acceleration),
            np.percentile(acceleration, 90),
            np.mean(tilt) / 90,
            (tilt[-1] - tilt[0]) / 90,
        ]
    )


def direction(path):
    """Abstain on short paths, diagonal movement or a substantial reversal."""
    x, y = path[-1] - path[0]
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    if max(abs(x), abs(y)) < 0.65 or math.hypot(x, y) < 0.8 * length:
        return UNKNOWN
    if abs(x) > 2 * abs(y):
        return "Sweep right" if x > 0 else "Sweep left"
    if abs(y) > 2 * abs(x):
        return "Sweep down" if y > 0 else "Sweep up"
    return UNKNOWN


@dataclass(frozen=True)
class Motion:
    ticks: tuple
    path: np.ndarray
    features: np.ndarray
    label: str
    side: str


class Segmenter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.frames = deque(maxlen=MAX_FRAMES)
        self.moving = False
        self.quiet = None
        self.side = None
        self.rest_until = -1

    @property
    def path(self):
        if not self.frames:
            return np.empty((0, 2))
        start = self.frames[0]
        return (np.stack([r[1] for r in self.frames]) - start[1]) / start[2]

    def update(self, hand, view, tick):
        if (
            not view.valid
            or view.local.scale < 0.055 * hand.width
            or not math.isfinite(tick)
        ):
            self.reset()
            return None
        if self.frames and (
            hand.handedness != self.side or not 0 < tick - self.frames[-1][0] <= MAX_GAP
        ):
            self.reset()
        self.side = hand.handedness
        centre = np.mean(hand.image[[0, 5, 9, 13, 17], :2], axis=0) * (
            hand.width,
            hand.height,
        )
        row = (tick, centre, view.local.scale, view.local.palm_orientation)
        if self.frames:
            then, prev, width, _ = self.frames[-1]
            step = np.linalg.norm(centre - prev) / width
            speed = step * 1000 / (tick - then)
            if (
                not self.moving
                and tick >= self.rest_until
                and speed >= 1.2
                and step >= 0.045
            ):
                self.moving = True
            if self.moving:
                if speed > 0.45:
                    self.quiet = None
                elif self.quiet is None:
                    self.quiet = tick
        self.frames.append(row)
        if not self.moving:
            while len(self.frames) > 3:
                self.frames.popleft()
            return None
        if len(self.frames) >= MAX_FRAMES:
            self.reset()
            self.rest_until = tick + 300
            return None
        if self.quiet is None or tick - self.quiet < 180:
            return None
        rows = list(self.frames)
        path = self.path
        self.reset()
        self.rest_until = tick + 300
        if len(rows) < 5:
            return None
        ticks = tuple(row[0] for row in rows)
        return Motion(
            ticks,
            path,
            signature(path, ticks, [r[3] for r in rows]),
            direction(path),
            hand.handedness,
        )
