"""Stable identifiers separate recognition labels from spoken shortcuts."""

from dataclasses import dataclass

from .communication import DEFAULT_PHRASES
from .rules import GESTURES


@dataclass(frozen=True)
class Entry:
    id: str
    label: str
    description: str
    kind: str = "static"
    enabled: bool = True


REGISTRY = (
    Entry(
        "palm",
        "Open Palm",
        "Straighten all four fingers. Keep your thumb away from your index finger.",
    ),
    Entry("fist", "Fist", "Curl your fingers and bring your thumb close to your palm."),
    Entry(
        "point", "Point", "Extend your index finger and curl the other three fingers."
    ),
    Entry(
        "v",
        "V Sign",
        "Spread your index and middle fingers. Curl your ring and little fingers.",
    ),
    Entry(
        "pinch",
        "Pinch",
        "Touch your thumb to your index finger. Extend at least two other fingers.",
    ),
    Entry(
        "sweep_left",
        "Sweep left",
        "Move an open hand to the left across the camera image.",
        "dynamic",
        False,
    ),
    Entry(
        "sweep_right",
        "Sweep right",
        "Move an open hand to the right across the camera image.",
        "dynamic",
        False,
    ),
)
ACTIVE = {e.label: e for e in REGISTRY if e.enabled and e.label in GESTURES}
MOTIONS = {e.label: e for e in REGISTRY if e.kind == "dynamic"}

# These are alternative meanings for familiar poses, never extra predictions.
SHORTCUTS = (
    *DEFAULT_PHRASES.values(),
    "Goodbye.",
    "No.",
    "Please.",
    "Sorry.",
    "Help, please.",
    "Water, please.",
    "I am hungry.",
    "Stop.",
    "I need a break.",
    "I am in pain.",
    "Please repeat that.",
    "I understand.",
    "Call my family.",
    "I need the bathroom.",
    "I am comfortable.",
)


def validate_mapping(phrases):
    if not isinstance(phrases, dict) or set(phrases) != set(ACTIVE):
        raise ValueError("Choose one phrase per supported gesture")
    if any(
        not isinstance(v, str) or not v.strip() or len(v) > 160 or not v.isprintable()
        for v in phrases.values()
    ):
        raise ValueError("Use between 1 and 160 printable characters for each phrase.")
    return {k: phrases[k].strip() for k in ACTIVE}
