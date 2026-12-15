"""Two-slot motion association. Anonymous tracks expire after a brief loss."""

from dataclasses import dataclass
from itertools import permutations
import math

import numpy as np

from .rules import UNKNOWN, classify


@dataclass
class Track:
    number: int
    side: str
    centre: np.ndarray
    velocity: np.ndarray
    tick: float


@dataclass(frozen=True)
class Pair:
    ids: tuple
    sides: tuple
    labels: tuple
    offset: tuple
    distance: float
    angle: float
    normal_angle: float
    synchrony: float
    radial_speed: float
    hypothesis: str


class Association:
    """Resolve up to two detections by predicted position and side agreement."""

    def __init__(self, grace_ms=250):
        self.grace_ms = grace_ms
        self.next_id = 1
        self.reset()

    def reset(self):
        self.tracks = []
        self.visible = ()
        self.ambiguous = False

    def update(self, hands, t, views=None):
        self.tracks = [
            track for track in self.tracks if 0 <= t - track.tick <= self.grace_ms
        ]
        self.visible = ()
        self.ambiguous = False
        if not hands or len(hands) > 2:
            return None
        measured = views or [h.views() for h in hands]
        if not all(v.image3d.valid for v in measured):
            return None
        centres = [np.mean(h.image[[0, 5, 9, 13, 17], :2], axis=0) for h in hands]

        # Prefer side labels but also allow motion to bridge a lost label.
        def cost(order):
            total = 0.0
            for index, slot in enumerate(order):
                if slot >= len(self.tracks):
                    total += 0.85
                    continue
                track = self.tracks[slot]
                predicted = track.centre + track.velocity * (t - track.tick) / 1000
                side = hands[index].handedness
                penalty = (
                    0.45
                    if "Unknown" not in (track.side, side) and track.side != side
                    else 0
                )
                total += np.linalg.norm(centres[index] - predicted) + penalty
            return total

        orders = sorted((cost(o), o) for o in permutations(range(2), len(hands)))
        if (
            self.tracks
            and len(self.tracks) == 2
            and orders[1][0] - orders[0][0] < 0.025
        ):
            self.ambiguous = True
            return None
        matched = []
        for i, slot in enumerate(orders[0][1]):
            side = hands[i].handedness
            if slot < len(self.tracks):
                previous = self.tracks[slot]
                delta = max(1, t - previous.tick)
                velocity = (centres[i] - previous.centre) * 1000 / delta
                track = Track(
                    previous.number,
                    previous.side if side == "Unknown" else side,
                    centres[i],
                    velocity,
                    t,
                )
                self.tracks[slot] = track
            else:
                track = Track(self.next_id, side, centres[i], np.zeros(2), t)
                self.next_id += 1
                self.tracks.append(track)
            matched.append((track, hands[i], measured[i].image3d))
        self.visible = tuple(x[0].number for x in matched)
        if len(matched) != 2:
            return None
        (a, ha, va), (b, hb, vb) = sorted(matched, key=lambda item: item[0].number)
        if (ha.width, ha.height) != (hb.width, hb.height):
            return None
        units = np.array([ha.width, ha.height]) / (
            (va.local.scale + vb.local.scale) / 2
        )
        offset = (b.centre - a.centre) * units
        length = float(np.linalg.norm(offset))
        if length < 0.15:
            self.ambiguous = True
            return None
        angle = math.degrees(math.atan2(offset[1], offset[0]))
        normals = float(np.dot(va.local.basis[:, 2], vb.local.basis[:, 2]))
        normal_angle = math.degrees(math.acos(np.clip(normals, -1, 1)))
        velocity_a, velocity_b = a.velocity * units, b.velocity * units
        radial = float(np.dot(velocity_b - velocity_a, offset) / length)
        sa, sb = map(float, (np.linalg.norm(velocity_a), np.linalg.norm(velocity_b)))
        sync = min(sa, sb) / max(sa, sb, 0.01)
        labels = (classify(va.features), classify(vb.features))
        hypothesis = UNKNOWN
        if labels == ("Open Palm", "Open Palm"):
            if sync > 0.55 and abs(radial) > 1.5:
                hypothesis = "Spread apart" if radial > 0 else "Move together"
            elif max(sa, sb) < 0.65:
                hypothesis = "Both palms"
        elif labels == ("Fist", "Fist") and max(sa, sb) < 0.65:
            hypothesis = "Both fists"
        return Pair(
            (a.number, b.number),
            (a.side, b.side),
            labels,
            tuple(map(float, offset)),
            length,
            angle,
            normal_angle,
            sync,
            radial,
            hypothesis,
        )
