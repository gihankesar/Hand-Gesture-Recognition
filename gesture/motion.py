"""Explicitly segmented, offline-only movement experiments. No live speech."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from .records import Guide, Record, decode, save
from .rules import UNKNOWN
from .views import Landmarks
from .vocabulary import MOTIONS


SCHEMA = "gesture.motion/1"
LABELS = (*MOTIONS, UNKNOWN)
MAX_FRAMES = 100
MAX_GAP = 250


@dataclass(frozen=True)
class Clip:
    row: dict
    path: np.ndarray | None
    tilt: tuple = ()

    @property
    def participant(self):
        return self.row["participant"]

    @property
    def session(self):
        return self.row["session"]

    @property
    def condition(self):
        return tuple(self.row[k] for k in ("label", "target_deg", "distance"))

    def encode(self):
        return self.row


def trajectory(hands):
    """Keep screen movement. A wrist-local transform would remove translation."""
    points = np.stack([h.image for h in hands])[:, :, :2]
    points *= (hands[0].width, hands[0].height)
    palm = points[:, [0, 5, 9, 13, 17]].mean(axis=1)
    width = np.linalg.norm(points[0, 5] - points[0, 17])
    if width < 1:
        raise ValueError("Face the palm toward the camera at the start")
    return (palm - palm[0]) / width


def validate(row):
    if not isinstance(row, dict) or row.get("schema") != SCHEMA:
        raise ValueError("Expected a motion clip")
    ticks, frames = row["time_ms"], row["frames"]
    if (
        not isinstance(ticks, list)
        or not isinstance(frames, list)
        or len(ticks) != len(frames)
    ):
        raise ValueError("Expected a timestamp for each frame")
    if row["skipped"] is True and not ticks:
        decode(dict(row, schema="gesture.landmarks/1", image=None, world=None), LABELS)
        return Clip(row, None)
    if (
        row["skipped"] is not False
        or not 5 <= len(ticks) <= MAX_FRAMES
        or any(type(t) is not int or t < 0 for t in ticks)
        or any(not 0 < b - a <= MAX_GAP for a, b in zip(ticks, ticks[1:]))
    ):
        raise ValueError("Record 5–100 consecutive frames of one hand, without gaps")
    hands = []
    for frame in frames:
        record = decode(
            dict(
                row,
                schema="gesture.landmarks/1",
                image=frame["image"],
                world=frame["world"],
                status=frame["status"],
            ),
            LABELS,
        )
        if not Guide.complete_pair(frame):
            raise ValueError("Missing or invalid geometry in motion clip")
        hands.append(record.hand)
    from .local_geometry import extract_local

    tilt = tuple(
        extract_local(h.image * (h.width, h.height, h.width)).palm_orientation
        for h in hands
    )
    return Clip(row, trajectory(hands), tilt)


def read_clips(paths):
    seen = set()
    for path in paths:
        with Path(path).open(encoding="utf8") as file:
            for i, line in enumerate(file, 1):
                try:
                    clip = validate(json.loads(line))
                    key = clip.row["capture"]
                    if key in seen:
                        raise ValueError("Duplicate clip")
                    seen.add(key)
                except (ValueError, KeyError, TypeError, OverflowError) as exc:
                    raise ValueError(f"{path}:{i}: {exc}") from exc
                yield clip


class MotionGuide(Guide):
    labels = LABELS
    reader = staticmethod(read_clips)

    @staticmethod
    def complete_pair(row):
        return not row["skipped"]

    def skip(self, width, height):
        self.capture([], skip_size=(width, height))

    def capture(self, segment, *, skip_size=None):
        if not self.condition or (not segment and not skip_size):
            raise ValueError("Start a new segment at an active prompt")
        if len(segment) > MAX_FRAMES:
            raise ValueError("Keep each clip under 101 frames")
        skipped = skip_size is not None
        header = None
        frames = []
        ticks = []
        for tick, hand in (
            [(0, Landmarks(None, None, *skip_size, "Unknown"))] if skipped else segment
        ):
            if header and (hand.width, hand.height, hand.handedness) != (
                header["width"],
                header["height"],
                header["handedness"],
            ):
                raise ValueError("Keep the same hand and camera throughout")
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
            image, world = row.pop("image"), row.pop("world")
            if not skipped:
                frames.append(dict(image=image, world=world, status=row.pop("status")))
                ticks.append(tick)
            if header is None:
                header = row
        encoded = dict(header, schema=SCHEMA, time_ms=ticks, frames=frames)
        validate(encoded)
        save(self.path, [*self.rows, encoded])
        self.rows.append(encoded)
        self.index += 1
        return not skipped


def dtw(a, b):
    """Euclidean local cost with monotone insert, delete and diagonal steps."""
    distances = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    costs = np.full(len(b) + 1, np.inf)
    costs[0] = 0
    for row in distances:
        diagonal = costs[0]
        costs[0] = np.inf
        for j, d in enumerate(row, 1):
            diagonal, costs[j] = costs[j], d + min(diagonal, costs[j], costs[j - 1])
    return float(costs[-1] / (len(a) + len(b)))


def nearest(training, limit):
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("Require a positive distance limit")
    templates = [(s.label, s.views) for s in training if s.label in MOTIONS]

    def predict(path):
        distances = {
            key: min(
                (dtw(p, path) for label, p in templates if label == key), default=np.inf
            )
            for key in MOTIONS
        }
        best, second = sorted(distances, key=distances.get)
        return best if distances[best] < min(limit, distances[second]) else UNKNOWN

    return predict
