"""Optional geometric risk indicators. No probability or visibility assumption."""

from dataclasses import dataclass
import numpy as np

from .rules import UNKNOWN, classify


@dataclass(frozen=True)
class Quality:
    span: float
    speed: float
    drift: float
    tilt: float
    disagreement: bool
    warnings: tuple[str, ...]

    @property
    def usable(self):
        return not self.warnings


class Reliability:
    """Keep one previous observation, never raw video."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None

    def measure(self, hand, views, now):
        iv, wv = views.image3d, views.world3d
        if not iv.valid or hand.width <= 0 or hand.height <= 0:
            self.reset()
            return Quality(0, 0, 0, 0, False, ("Image geometry unavailable",))
        local = iv.local
        span = local.scale / hand.width
        points = local.coordinates
        centre = local.origin[:2]
        indices = [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]
        bones = np.linalg.norm(points[np.array(indices) + 1] - points[indices], axis=1)
        speed = drift = 0.0
        if self.previous:
            then, side, last, lengths = self.previous
            if side == hand.handedness and 0 < now - then <= 250:
                speed = float(
                    np.linalg.norm(centre - last) / local.scale * 1000 / (now - then)
                )
                drift = float(
                    np.median(abs(bones - lengths) / np.maximum(lengths, 0.01))
                )
        self.previous = now, hand.handedness, centre, bones
        conflict = wv.valid and classify(iv.features) != classify(wv.features)
        warnings = []
        if not 0.055 <= span <= 0.60:
            warnings.append("Adjust distance from the camera")
        if np.any((hand.image[:, :2] < 0) | (hand.image[:, :2] > 1)):
            warnings.append("Keep fingertips and wrist inside the frame")
        if local.palm_orientation > 78:
            warnings.append("Turn your palm toward the camera")
        if speed > 5:
            warnings.append("Hold still")
        if drift > 0.32:
            warnings.append("Wait for a steadier view")
        if not wv.valid:
            warnings.append("Depth geometry unavailable")
        if conflict:
            warnings.append("The two views disagree")
        return Quality(
            float(span),
            speed,
            drift,
            float(local.palm_orientation),
            bool(conflict),
            tuple(warnings),
        )


def candidate(hand, view):
    """Supplemental, screen-relative pose hypotheses for inspection only."""
    if not view.valid or hand.image is None:
        return UNKNOWN
    f = view.features
    pattern = tuple(
        1 if min(p, d) >= 160 else 0 if p <= 110 else -1 for p, d in zip(f.pip, f.dip)
    )
    # Never reinterpret a pinch through the long-finger pattern.
    if f.thumb_index_gap < 0.30:
        return UNKNOWN
    if pattern == (1, 1, 1, 0):
        return "Three"
    if pattern == (1, 1, 0, 0) and f.spread <= 0.28:
        return "Two together"
    xy = hand.image[:, :2] * (hand.width, hand.height)
    if pattern == (1, 0, 0, 0):
        dx, dy = xy[8] - xy[5]
        if abs(dx) > max(0.45 * view.local.scale, 2 * abs(dy)):
            return "Point right" if dx > 0 else "Point left"
    if pattern == (0, 0, 0, 0) and f.thumb_ip >= 155 and f.thumb_palm_gap > 1.1:
        dx, dy = xy[4] - xy[2]
        if abs(dy) > max(0.28 * view.local.scale, 2 * abs(dx)):
            return "Thumb down" if dy > 0 else "Thumb up"
    return UNKNOWN
