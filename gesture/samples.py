"""Construct one observation per capture with explicit validation groups."""

import ast
import csv
from dataclasses import dataclass
from .geometry import Articulation, Features
import numpy as np
from .records import read_records
from .rules import UNKNOWN
from .views import MODES, View, Views


@dataclass(frozen=True)
class Sample:
    label: str
    views: (
        Views | np.ndarray | tuple
    )  # paired static features or a normalized trajectory
    group: str
    orientation: str = "unreported"
    distance: str = "unreported"


def raw_samples(paths):
    records = list(read_records(paths))
    complete = [
        (r, v)
        for r in records
        if (v := r.hand.views()).image3d.valid and v.world3d.valid
    ]
    by_person = len({r.participant for r, v in complete}) > 1
    samples = [
        Sample(
            r.label,
            v,
            r.participant if by_person else r.participant + "/" + r.session,
            str(r.target_deg),
            r.distance,
        )
        for r, v in complete
    ]
    return (
        samples,
        "participant" if by_person else "session",
        len(records) - len(samples),
    )


def legacy_features(row):
    def joints(name):
        values = ast.literal_eval(row[name])
        if not isinstance(values, (tuple, list)) or len(values) != 4:
            raise ValueError("Expected four joint angles")
        return tuple(map(float, values))

    articulation = None

    has_finger_base = bool(row.get("finger_base"))
    has_thumb_mcp = bool(row.get("thumb_mcp"))

    if has_finger_base != has_thumb_mcp:
        raise ValueError("Incomplete L1 articulation data")

    if has_finger_base:
        articulation = Articulation(
            finger_base=joints("finger_base"),
            pip=joints("pip"),
            dip=joints("dip"),
            thumb_mcp=float(row["thumb_mcp"]),
            thumb_ip=float(row["thumb_ip"]),
        )

    f = Features(
        joints("pip"),
        joints("dip"),
        *(
            float(row[name])
            for name in (
                "index_base",
                "thumb_ip",
                "thumb_direction",
                "thumb_index_gap",
                "thumb_palm_gap",
                "spread",
                "thumb_reference_angle",
                "palm_orientation",
            )
        ),
        articulation=articulation,
    )
    def joints(name):
        values = ast.literal_eval(row[name])
        if not isinstance(values, (tuple, list)) or len(values) != 4:
            raise ValueError("Expected four joint angles")
        return tuple(map(float, values))

        articulation = None

    # Older CSV datasets do not contain these L1 measurements.
    if row.get("finger_base") and row.get("thumb_mcp"):
        articulation = Articulation(
            finger_base=joints("finger_base"),
            pip=joints("pip"),
            dip=joints("dip"),
            thumb_mcp=float(row["thumb_mcp"]),
            thumb_ip=float(row["thumb_ip"]),
        )

    f = Features(
        joints("pip"),
        joints("dip"),
        *(
            float(row[name])
            for name in (
                "index_base",
                "thumb_ip",
                "thumb_direction",
                "thumb_index_gap",
                "thumb_palm_gap",
                "spread",
                "thumb_reference_angle",
                "palm_orientation",
            )
        ),
        articulation=articulation,
    )
    view = View(f, None, "legacy")
    if (
        not 0 <= f.palm_orientation <= 90
        or not np.isfinite(view.vector("geometry")).all()
    ):
        raise ValueError("Invalid v2 features")
    return view


def legacy_samples(path):
    captures = {}
    with open(path, newline="", encoding="utf-8-sig") as file:
        for r in csv.DictReader(file):
            mode = r["geometry"]
            if mode not in MODES:
                continue
            label = r["gesture"]
            if label not in ("Open Palm", "Four Fingers"):
                raise ValueError("Expected the two-class v2 dataset")
            condition = r["rotation"] + "/" + r["distance"]
            key = r["sample_id"]
            previous, group, parts = captures.setdefault(key, (label, condition, {}))
            if not key or (previous, group) != (label, condition) or mode in parts:
                raise ValueError("Conflicting or duplicate v2 capture")
            parts[mode] = legacy_features(r) if r["valid"] == "1" else None
    samples = [
        Sample(label, Views(**parts), group, *group.split("/", 1))
        for label, group, parts in captures.values()
        if all(parts.get(m) is not None for m in MODES)
    ]
    return samples, "condition", len(captures) - len(samples)


def folds(samples):
    """Leave one entire group out. Refuse folds missing a training class."""
    groups = sorted({s.group for s in samples})
    classes = {s.label for s in samples} - {UNKNOWN}
    if len(groups) < 2 or len(classes) < 2:
        raise ValueError("Need at least two groups and two known classes")
    for group in groups:
        train = [s for s in samples if s.group != group and s.label != UNKNOWN]
        test = [s for s in samples if s.group == group]
        if {s.label for s in train} != classes:
            raise ValueError(f"Training fold missing a class when holding out {group}")
        yield train, test
