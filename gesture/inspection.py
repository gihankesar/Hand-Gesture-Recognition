"""Bounded private session review with non-destructive label corrections."""

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

from .motion import read_clips, SCHEMA as DYNAMIC, LABELS as MOVEMENTS
from .movement import direction
from .records import read_records, LABELS, save
from .rules import classify
from .views import Landmarks


@dataclass(frozen=True)
class Step:
    index: int
    hand: Landmarks
    elapsed: int
    label: str
    trace: np.ndarray | None = None
    position: int = 0


@dataclass
class Session:
    rows: list
    steps: list
    labels: tuple
    summary: str
    distribution: list

    def corrected(self, index, label, path):
        path = Path(path)
        if path.suffix.lower() != ".jsonl" or path.exists():
            raise ValueError("Choose a new JSONL file to preserve the original")
        if (
            label not in self.labels
            or not 0 <= index < len(self.rows)
            or self.rows[index]["skipped"]
        ):
            raise ValueError("Select a valid sample and supported correction")
        rows = self.rows.copy()
        rows[index] = dict(rows[index], label=label)
        save(path, rows)


def inspect(path, cancel=None):
    path = Path(path)
    if path.stat().st_size > 24 * 1024**2:
        raise ValueError("Open a smaller session, up to 24 MiB")
    with path.open(encoding="utf8") as f:
        first = json.loads(f.readline())
    dynamic = first.get("schema") == DYNAMIC if isinstance(first, dict) else False
    reader = read_clips if dynamic else read_records
    rows, steps, features = [], [], []
    skipped = invalid = 0
    for i, sample in enumerate(reader([path])):
        if cancel and cancel.is_set():
            raise ValueError("Review cancelled")
        row = sample.encode()
        rows.append(row)
        if row["skipped"]:
            skipped += 1
            continue
        if dynamic:
            hands = [
                Landmarks(
                    np.asarray(v["image"]),
                    np.asarray(v["world"]),
                    row["width"],
                    row["height"],
                    row["handedness"],
                )
                for v in row["frames"]
            ]
            trace = sample.path
            ticks = row["time_ms"]
            motion = direction(trace)
        else:
            hands = [sample.hand]
            trace = None
            ticks = [0]
        for n, h in enumerate(hands):
            views = h.views()
            if views.image3d.valid:
                feat = views.image3d.features
                features.append((feat.palm_orientation, feat.thumb_index_gap))
            if not (views.image3d.valid and views.world3d.valid):
                invalid += 1
            steps.append(
                Step(
                    i,
                    h,
                    ticks[n] - ticks[0],
                    motion if dynamic else classify(views.image3d.features),
                    trace,
                    n,
                )
            )
            if len(steps) > 2400:
                raise ValueError("Review at most 2400 frames per file")
    if not steps:
        raise ValueError("No captured hands in this session")
    info = f"{len(rows)} attempts · {skipped} skipped · {invalid} incomplete frames"
    histogram = []
    if features:
        a, b = np.asarray(features).T
        histogram = np.histogram(a, bins=9, range=(0, 90))[0].tolist()
        if len(a) > 2 and min(np.std(a), np.std(b)) > 1e-8:
            info += f" · tilt vs pinch r = {np.corrcoef(a, b)[0, 1]:.2f}"
    return Session(rows, steps, MOVEMENTS if dynamic else LABELS, info, histogram)
