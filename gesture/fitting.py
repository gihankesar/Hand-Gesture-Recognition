"""Conservative local calibration. Proposed settings never install themselves."""

from dataclasses import dataclass
import statistics

from .calibration import Calibration
from .rules import GESTURES, UNKNOWN, Thresholds, classify

PLAN = ("Open Palm", "Fist", "V Sign", "Pinch", *GESTURES, UNKNOWN)


@dataclass(frozen=True)
class Reading:
    side: str
    features: object
    span: float
    tilt: float
    brightness: float
    speed: float
    drift: float


def check(readings, side=None):
    if len(readings) < 8:
        raise ValueError("Hold one hand still for eight previews")
    for r in readings:
        if r.side not in ("Left", "Right") or r.side != (side or readings[0].side):
            raise ValueError("Keep the same hand visible")
        if not 35 <= r.brightness <= 230:
            raise ValueError("Adjust lighting and avoid strong backlight")
        if not 0.08 <= r.span <= 0.48 or r.tilt > 55:
            raise ValueError(
                "Face the camera and keep the whole hand at a comfortable distance"
            )
        if not 0 <= r.speed < 1.5 or not 0 <= r.drift < 0.13:
            raise ValueError("Hold steady and try again")
    if max(r.span for r in readings) / min(r.span for r in readings) > 1.16:
        raise ValueError("Keep a steady distance")
    return readings[len(readings) // 2]


def suggest(samples, hold):
    """Derive bounded thresholds, then independently check fresh repetitions."""
    if len(samples) != len(PLAN) or hold not in (450, 600, 800):
        raise ValueError("Complete the guided check first")
    check(samples)
    palm, fist, v, pinch = [s.features for s in samples[:4]]
    extended = min(*palm.pip, *palm.dip)
    curled = max(fist.pip)
    if extended - curled < 32:
        raise ValueError(
            "The open and closed poses overlap. Keep the defaults or repeat."
        )

    def bounded(value, low, high):
        return round(min(high, max(low, value)), 3)

    limits = Thresholds(
        straight=bounded(extended - 15, 145, 165),
        curled=bounded(curled + 15, 100, 125),
        pinch_gap=bounded(pinch.thumb_index_gap + 0.06, 0.15, 0.26),
        v_spread=bounded(v.spread - 0.08, 0.32, 0.5),
        fist_thumb_reach=bounded(fist.thumb_palm_gap + 0.12, 0.85, 1.12),
    )
    for label, r in zip(PLAN, samples):
        if classify(r.features, limits) != label:
            raise ValueError(
                f"{label} needs another check. Retake that step or keep existing settings."
            )
    extra = 100 if statistics.median(s.drift for s in samples) > 0.07 else 0
    return Calibration(hold_ms=hold + extra, limits=limits)
