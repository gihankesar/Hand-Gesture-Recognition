"""Version 1 of the private, one-frame-per-attempt dataset."""

from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
import json
import os
from pathlib import Path
import re
import tempfile
from uuid import uuid4

import numpy as np

from .rules import GESTURES, UNKNOWN
from .views import Landmarks, MODES, coordinates

SCHEMA = "gesture.landmarks/1"
LABELS = (*GESTURES, UNKNOWN)
TARGETS = (0, 45, 90)
DISTANCES = ("near", "far")


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", value):
        raise ValueError("Use a short anonymous code with letters, digits, _ or -")
    return value


def quality(hand):
    views = hand.views()
    return {name: getattr(views, name).status for name in MODES}


@dataclass(frozen=True)
class Record:
    participant: str
    session: str
    capture: str
    timestamp: str
    label: str
    target_deg: int
    distance: str
    hand: Landmarks
    lighting: str | None = None
    camera: str | None = None
    skipped: bool = False

    @property
    def condition(self):
        return self.label, self.target_deg, self.distance

    def encode(self):
        h = self.hand
        return dict(
            schema=SCHEMA,
            participant=self.participant,
            session=self.session,
            capture=self.capture,
            timestamp=self.timestamp,
            label=self.label,
            target_deg=self.target_deg,
            distance=self.distance,
            handedness=h.handedness,
            width=h.width,
            height=h.height,
            lighting=self.lighting,
            camera=self.camera,
            image=None if h.image is None else h.image.tolist(),
            world=None if h.world is None else h.world.tolist(),
            status=quality(h),
            skipped=self.skipped,
        )


def decode(row, labels=LABELS):
    if not isinstance(row, dict) or row.get("schema") != SCHEMA:
        raise ValueError("Unsupported landmark schema")
    for name in ("participant", "session", "capture"):
        identifier(row[name])
    for name in ("lighting", "camera"):
        if row.get(name) is not None:
            identifier(row[name])
    if datetime.fromisoformat(row["timestamp"]).tzinfo is None:
        raise ValueError("Timezone required")
    if (
        row["label"] not in labels
        or row["distance"] not in DISTANCES
        or type(row["target_deg"]) is not int
        or row["target_deg"] not in TARGETS
        or row["handedness"] not in ("Left", "Right", "Unknown")
    ):
        raise ValueError("Invalid label, condition or handedness")
    for key in ("width", "height"):
        if type(row[key]) is not int or not 0 < row[key] <= 16384:
            raise ValueError("Invalid frame dimensions")

    def parse(key):
        if row[key] is None:
            return None
        if (
            np.asarray(row[key]).dtype.kind not in "iuf"
            or coordinates(row[key]) is None
        ):
            raise ValueError(f"{key} must have 21 finite numeric triples")
        return coordinates(row[key])

    hand = Landmarks(
        parse("image"), parse("world"), row["width"], row["height"], row["handedness"]
    )
    skipped = row.get("skipped", False)
    if type(skipped) is not bool or (
        skipped and (hand.image is not None or hand.world is not None)
    ):
        raise ValueError("A skipped prompt cannot have landmarks")
    if row["status"] != quality(hand):
        raise ValueError("Recorded quality does not match landmarks")
    return Record(
        row["participant"],
        row["session"],
        row["capture"],
        row["timestamp"],
        row["label"],
        row["target_deg"],
        row["distance"],
        hand,
        row.get("lighting"),
        row.get("camera"),
        skipped,
    )


def read_records(paths):
    seen = set()
    for path in paths:
        with Path(path).open(encoding="utf-8") as file:
            for line_no, line in enumerate(file, 1):
                try:
                    record = decode(json.loads(line))
                    if record.capture in seen:
                        raise ValueError("Repeated capture ID")
                    seen.add(record.capture)
                except (TypeError, ValueError, KeyError, OverflowError) as error:
                    raise ValueError(f"{path}:{line_no}: {error}") from error
                yield record


def save(path, rows):
    """Rewrite in the same directory. Publish only after the file is complete."""
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf-8", delete=False
    ) as file:
        temp = Path(file.name)
        try:
            for row in rows:
                file.write(
                    json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
                )
            file.flush()
            os.fsync(file.fileno())
            file.close()
            temp.replace(path)
        finally:
            file.close()
            temp.unlink(missing_ok=True)


class Guide:
    """Advance on complete pairs. Retain invalid attempts for coverage analysis."""

    labels = LABELS
    reader = staticmethod(read_records)

    def __init__(
        self,
        path,
        participant,
        session,
        repeats=3,
        *,
        resume=False,
        lighting=None,
        camera=None,
    ):
        self.path = Path(path)
        self.participant, self.session = identifier(participant), identifier(session)
        self.lighting = identifier(lighting) if lighting is not None else None
        self.camera = identifier(camera) if camera is not None else None
        if repeats < 1:
            raise ValueError("Require positive repeat count")
        self.plan = list(product(self.labels, TARGETS, DISTANCES)) * repeats
        self.rows = []
        self.index = 0
        if resume:
            for record in self.reader([self.path]):
                if (record.participant, record.session) != (
                    participant,
                    session,
                ) or self.condition != record.condition:
                    raise ValueError("Session or capture plan mismatch")
                row = record.encode()
                self.rows.append(row)
                self.index += self.advanced(row)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.touch(exist_ok=False)

    @staticmethod
    def complete_pair(row):
        return all(row["status"][m] == "ok" for m in MODES)

    @property
    def condition(self):
        return self.plan[self.index] if self.index < len(self.plan) else None

    @classmethod
    def advanced(cls, row):
        return row["skipped"] or cls.complete_pair(row)

    def prompt(self):
        if self.condition is None:
            count = sum(self.complete_pair(row) for row in self.rows)
            return f"Done! {count} pairs. U to undo or Q to exit."
        gesture, angle, distance = self.condition
        return f"{self.index}/{len(self.plan)} complete   |   {gesture}   {angle} deg   {distance}"

    def capture(self, hands):
        if len(hands) != 1 or self.condition is None:
            raise ValueError("One detected hand and an active prompt required")
        return self._record(hands[0], False)

    def skip(self, width, height):
        """Respect an uncomfortable or inaccessible target. No points recorded."""
        if self.condition is not None:
            self._record(Landmarks(None, None, width, height, "Unknown"), True)

    def _record(self, hand, skipped):
        record = Record(
            self.participant,
            self.session,
            uuid4().hex,
            datetime.now(timezone.utc).isoformat(),
            *self.condition,
            hand,
            self.lighting,
            self.camera,
            skipped,
        )
        row = record.encode()
        decode(row)
        save(self.path, [*self.rows, row])
        self.rows.append(row)
        self.index += self.advanced(row)
        return self.complete_pair(row)

    def undo(self):
        if self.rows:
            save(self.path, self.rows[:-1])
            self.index -= self.advanced(self.rows.pop())
