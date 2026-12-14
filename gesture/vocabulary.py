"""Stable identifiers separate recognition labels from spoken shortcuts."""

from dataclasses import dataclass

from .communication import DEFAULT_PHRASES
from .rules import GESTURES

SCHEMA = "gesture.registry/2"


@dataclass(frozen=True)
class Entry:
    id: str
    label: str
    description: str
    kind: str = "static"
    enabled: bool = True
    hands: int = 1
    orientation: str = "any"
    side: str = "Either"
    status: str = "implemented"
    requires: str = "usable static geometry"
    phrase: str = ""

    def __post_init__(self):
        if (
            not self.id
            or not self.label
            or not self.description
            or self.label in ("Unknown", "No hand")
        ):
            raise ValueError("A gesture needs a unique ID, name and instructions")
        if (
            self.hands not in (1, 2)
            or self.side not in ("Either", "Left", "Right")
            or self.kind not in ("static", "dynamic", "personal")
        ):
            raise ValueError("Invalid recognition requirements")
        if self.status not in ("implemented", "research", "proposed", "personal"):
            raise ValueError("Unsupported validation state")
        if self.enabled and (
            self.status in ("research", "proposed")
            or self.hands != 1
            or self.kind == "dynamic"
        ):
            raise ValueError("Research gestures cannot be enabled for communication")

    def accepts(self, hands):
        return len(hands) == self.hands and (
            self.side == "Either" or hands[0].handedness == self.side
        )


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
    *(
        Entry(
            slug,
            name,
            instruction,
            enabled=False,
            status="research",
            orientation=axis,
            requires="unambiguous finger pattern and direction",
        )
        for slug, name, instruction, axis in [
            (
                "three",
                "Three",
                "Extend index, middle and ring. Curl the little finger comfortably.",
                "any",
            ),
            (
                "two_close",
                "Two together",
                "Keep index and middle straight and close together. Curl the last two.",
                "any",
            ),
            (
                "thumb_up",
                "Thumb up",
                "Curl four fingers loosely. Extend the thumb upward.",
                "up",
            ),
            (
                "thumb_down",
                "Thumb down",
                "Only if comfortable, point the extended thumb downward.",
                "down",
            ),
            (
                "point_left",
                "Point left",
                "Point toward screen left with one index finger.",
                "left",
            ),
            (
                "point_right",
                "Point right",
                "Point toward screen right with one index finger.",
                "right",
            ),
        ]
    ),
    *(
        Entry(
            "sweep_" + direction,
            "Sweep " + direction,
            "Move an open hand toward screen " + direction + ".",
            "dynamic",
            False,
            orientation=direction,
            status="research",
            requires="segmented screen trajectory",
        )
        for direction in ("left", "right", "up", "down")
    ),
    *(
        Entry(
            slug,
            name,
            instruction,
            kind,
            False,
            hands=2,
            status="research",
            requires="two continuous valid tracks",
        )
        for slug, name, instruction, kind in [
            ("palms", "Both palms", "Show two open palms side by side.", "static"),
            ("fists", "Both fists", "Curl both hands into relaxed fists.", "static"),
            (
                "apart",
                "Spread apart",
                "Start with open palms and move them apart.",
                "dynamic",
            ),
            (
                "together",
                "Move together",
                "Move two open palms closer without touching.",
                "dynamic",
            ),
        ]
    ),
)
ACTIVE = {e.label: e for e in REGISTRY if e.enabled and e.label in GESTURES}
# Preserve the version 1 guided capture plan and existing session files.
MOTIONS = {e.label: e for e in REGISTRY if e.id in ("sweep_left", "sweep_right")}


def registry(custom=(), phrases=None):
    """Serializable manifest for SDK clients. Candidates have no output mapping."""
    from dataclasses import asdict

    items = (*REGISTRY, *custom)
    if any(
        len(set(getattr(e, key).casefold() for e in items)) != len(items)
        for key in ("label", "id")
    ):
        raise ValueError("Duplicate gesture name or ID")
    mapping = validate_mapping(phrases if phrases is not None else DEFAULT_PHRASES)
    return dict(
        schema=SCHEMA,
        entries=[dict(asdict(e), phrase=mapping.get(e.label, e.phrase)) for e in items],
    )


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
