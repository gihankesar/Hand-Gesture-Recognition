"""Validated records and JSONL storage for the L2 index-finger experiment.

This module deliberately has no OpenCV or MediaPipe dependency. It stores the
original 21 image-space and 21 world-space hand landmarks so geometric
representations can be recalculated later.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Iterable, Sequence
from uuid import uuid4


LABELS = ("Extended", "Partially Flexed", "Curled")
ORIENTATIONS = ("Front", "Rotated", "Side")
HANDEDNESS_VALUES = ("Left", "Right", "Unknown")
LANDMARK_COUNT = 21


def _xyz(landmark: object) -> tuple[float, float, float]:
    """Convert a MediaPipe landmark or a 3-value sequence into finite XYZ."""
    if all(hasattr(landmark, name) for name in ("x", "y", "z")):
        values = (getattr(landmark, "x"), getattr(landmark, "y"),
                  getattr(landmark, "z"))
    else:
        try:
            values = tuple(landmark)  # type: ignore[arg-type]
        except TypeError as error:
            raise ValueError("Each landmark must expose x/y/z or be a 3-value sequence.") from error

    if len(values) != 3:
        raise ValueError("Each landmark must contain exactly three coordinates.")

    try:
        point = tuple(float(value) for value in values)
    except (TypeError, ValueError) as error:
        raise ValueError("Landmark coordinates must be numeric.") from error

    if not all(math.isfinite(value) for value in point):
        raise ValueError("Landmark coordinates must all be finite.")

    return point  # type: ignore[return-value]


def _landmark_set(
    landmarks: Iterable[object],
    field_name: str,
) -> tuple[tuple[float, float, float], ...]:
    try:
        points = tuple(_xyz(point) for point in landmarks)
    except TypeError as error:
        raise ValueError(f"{field_name} must be an iterable of 21 landmarks.") from error

    if len(points) != LANDMARK_COUNT:
        raise ValueError(
            f"{field_name} must contain exactly {LANDMARK_COUNT} landmarks; "
            f"received {len(points)}."
        )
    return points


def _utc_timestamp(value: str | datetime | None) -> str:
    if value is None:
        moment = datetime.now(timezone.utc)
    elif isinstance(value, datetime):
        moment = value
        if moment.tzinfo is None:
            raise ValueError("A supplied datetime must include timezone information.")
        moment = moment.astimezone(timezone.utc)
    elif isinstance(value, str):
        try:
            moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError("timestamp_utc must be a valid ISO-8601 timestamp.") from error
        if moment.tzinfo is None:
            raise ValueError("timestamp_utc must include timezone information.")
        moment = moment.astimezone(timezone.utc)
    else:
        raise ValueError("timestamp_utc must be a string, datetime, or None.")

    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass(frozen=True)
class L2Record:
    """One labelled observation; study identifiers must be pseudonymous."""

    sample_id: str
    label: str
    orientation: str
    image_landmarks: tuple[tuple[float, float, float], ...]
    world_landmarks: tuple[tuple[float, float, float], ...]
    handedness: str
    frame_width: int
    frame_height: int
    timestamp_utc: str
    participant_id: str | None = None
    session_id: str | None = None
    trial_id: str | None = None

    @classmethod
    def create(
        cls,
        *,
        label: str,
        orientation: str,
        image_landmarks: Iterable[object],
        world_landmarks: Iterable[object],
        handedness: str = "Unknown",
        frame_width: int,
        frame_height: int,
        timestamp_utc: str | datetime | None = None,
        sample_id: str | None = None,
        participant_id: str | None = None,
        session_id: str | None = None,
        trial_id: str | None = None,
    ) -> "L2Record":
        """Validate and create a record from MediaPipe landmarks or XYZ tuples."""
        if label not in LABELS:
            raise ValueError(f"label must be one of {LABELS}; received {label!r}.")
        if orientation not in ORIENTATIONS:
            raise ValueError(
                f"orientation must be one of {ORIENTATIONS}; received {orientation!r}."
            )
        if handedness not in HANDEDNESS_VALUES:
            raise ValueError(
                f"handedness must be one of {HANDEDNESS_VALUES}; "
                f"received {handedness!r}."
            )
        if isinstance(frame_width, bool) or not isinstance(frame_width, int) or frame_width <= 0:
            raise ValueError("frame_width must be a positive integer.")
        if isinstance(frame_height, bool) or not isinstance(frame_height, int) or frame_height <= 0:
            raise ValueError("frame_height must be a positive integer.")
        if sample_id is not None and (not isinstance(sample_id, str) or not sample_id.strip()):
            raise ValueError("sample_id must be a non-empty string when supplied.")
        identifiers = {
            "participant_id": participant_id,
            "session_id": session_id,
            "trial_id": trial_id,
        }
        for field_name, value in identifiers.items():
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{field_name} must be a non-empty string when supplied.")

        return cls(
            sample_id=sample_id or str(uuid4()),
            label=label,
            orientation=orientation,
            image_landmarks=_landmark_set(image_landmarks, "image_landmarks"),
            world_landmarks=_landmark_set(world_landmarks, "world_landmarks"),
            handedness=handedness,
            frame_width=frame_width,
            frame_height=frame_height,
            timestamp_utc=_utc_timestamp(timestamp_utc),
            participant_id=participant_id,
            session_id=session_id,
            trial_id=trial_id,
        )

    def to_dict(self) -> dict:
        """Return a JSON-serializable representation."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: object) -> "L2Record":
        """Rehydrate one JSON record without changing its sample or timestamp."""
        if not isinstance(data, dict):
            raise ValueError("An L2 record must be a JSON object.")

        try:
            return cls.create(
                label=data["label"],
                orientation=data["orientation"],
                image_landmarks=data["image_landmarks"],
                world_landmarks=data["world_landmarks"],
                handedness=data["handedness"],
                frame_width=data["frame_width"],
                frame_height=data["frame_height"],
                timestamp_utc=data["timestamp_utc"],
                sample_id=data["sample_id"],
                participant_id=data.get("participant_id"),
                session_id=data.get("session_id"),
                trial_id=data.get("trial_id"),
            )
        except KeyError as error:
            raise ValueError(
                f"L2 record is missing required field {error.args[0]!r}."
            ) from error


def append_record(path: str | Path, record: L2Record) -> None:
    """Append one record as a single JSON object line, creating parent folders."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record.to_dict(), separators=(",", ":"), allow_nan=False))
        stream.write("\n")
