"""Analysis-only measurement target for the L2 index-finger experiment.

Established target:
- The L2 observation is index-finger flexion.
- PIP and DIP measurements come from gesture.geometry.extract.
- Index is digit 0 in Features.pip and Features.dip.

Provisional:
- The three L2 labels use the provisional instructed cues documented in
  LEARNING_LOG.md.
- They are metadata, not classifier outputs or evidence of threshold values.
- No label thresholds are defined here.

Unresolved protocol questions:
- How much within-state variation is expected per participant?
- How should repeated trials and participants be grouped for later evaluation?
- Should the final protocol use image 2D, image 3D or world 3D as primary?
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

from gesture.geometry import extract
from gesture.l2_records import L2Record


L2_COORDINATE_SPACES = ("image_2d", "image_3d", "world_3d")


@dataclass(frozen=True)
class L2IndexMeasurement:
    """Index PIP/DIP angles derived from one raw L2 record."""

    sample_id: str
    label: str
    coordinate_space: str
    status: str
    reason: str | None
    pip_degrees: float | None
    dip_degrees: float | None
    participant_id: str | None
    session_id: str | None
    trial_id: str | None


def measure_l2_record(
    record: L2Record,
    coordinate_space: str = "world_3d",
) -> L2IndexMeasurement:
    """Measure the existing index PIP/DIP representation for an L2 record."""
    if coordinate_space not in L2_COORDINATE_SPACES:
        raise ValueError(
            f"coordinate_space must be one of {L2_COORDINATE_SPACES}; "
            f"received {coordinate_space!r}."
        )

    if coordinate_space == "image_2d":
        points = tuple(
            (point[0] * record.frame_width, point[1] * record.frame_height)
            for point in record.image_landmarks
        )
    elif coordinate_space == "image_3d":
        points = tuple(
            (
                point[0] * record.frame_width,
                point[1] * record.frame_height,
                point[2] * record.frame_width,
            )
            for point in record.image_landmarks
        )
    else:
        points = record.world_landmarks

    features = extract(points)

    return L2IndexMeasurement(
        sample_id=record.sample_id,
        label=record.label,
        coordinate_space=coordinate_space,
        status="ok" if features is not None else "unusable_geometry",
        reason=(
            None
            if features is not None
            else "The geometry extractor rejected the selected landmark set."
        ),
        pip_degrees=features.pip[0] if features is not None else None,
        dip_degrees=features.dip[0] if features is not None else None,
        participant_id=record.participant_id,
        session_id=record.session_id,
        trial_id=record.trial_id,
    )


def measure_l2_record_all_spaces(
    record: L2Record,
) -> tuple[L2IndexMeasurement, ...]:
    """Return paired image 2D, image 3D and world 3D results for one record."""
    return tuple(
        measure_l2_record(record, coordinate_space)
        for coordinate_space in L2_COORDINATE_SPACES
    )


def load_l2_records(path: str | Path) -> tuple[L2Record, ...]:
    """Load validated L2 records from one JSONL file in analysis order."""
    source = Path(path)
    records: list[L2Record] = []

    with source.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in L2 file {source} at line {line_number}: {error.msg}"
                ) from error
            records.append(L2Record.from_dict(data))

    return tuple(records)


def measure_l2_records(
    records: Iterable[L2Record],
    coordinate_space: str = "world_3d",
) -> tuple[L2IndexMeasurement, ...]:
    """Measure each record in input order, preserving one slot per record."""
    return tuple(
        measure_l2_record(record, coordinate_space)
        for record in records
    )
