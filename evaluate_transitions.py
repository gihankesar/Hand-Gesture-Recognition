"""Score labelled decision streams. Defaults to synthetic software checks only."""

import argparse
from collections import deque, Counter
import csv
import json
from math import exp, isfinite
from pathlib import Path

import numpy as np

from gesture.communication import Confirmation
from gesture.continuous import ContinuousConfirmation
from gesture.rules import GESTURES, NO_HAND, UNKNOWN

METHODS = ("original", "continuous", "vote", "ema", "adaptive", "evidence")


def scenarios():
    """Each run starts a fresh session. One expected event per marked segment."""
    a, b, c = GESTURES[:3]
    for period in (20, 40, 80):
        for name, segments in {
            "direct": [(a, 1000, 1), (b, 1000, 1), (c, 1000, 1)],
            "unclear": [(a, 1000, 1), (UNKNOWN, 160, 0), (a, 1000, 0)],
            "return": [(a, 1000, 1), (b, 1000, 1), (a, 1000, 1)],
            "repeat": [(a, 1000, 1), (NO_HAND, 560, 0), (a, 1000, 1)],
            "brief": [(a, 1000, 1), (c, 480, 0), (b, 1000, 1)],
            "oscillation": [(a, 1000, 1)]
            + [(label, 80, 0) for label in (b, c) * 8]
            + [(a, 1000, 0)],
            "short": [(a, 720, 1), (b, 720, 1), (c, 720, 1)],
            "weak": [(a, 1000, 1), (b, 480, 0), (UNKNOWN, 240, 0), (b, 1000, 1)],
        }.items():
            rows = []
            for label, duration, expected in segments:
                for j in range(0, duration, period):
                    rows.append(
                        dict(
                            time_ms=len(rows) * period,
                            label=label,
                            score=0.35 if name == "weak" else 0.85,
                            expected=label if expected else "",
                        )
                    )
            yield f"{name}-{period}", rows


def replay(rows, method, hold=450, release=350):
    gate = (Confirmation if method == "original" else ContinuousConfirmation)(
        hold, release
    )
    previous = None
    window = deque(maxlen=5)
    support = Counter()
    count = 0
    last = None
    events = []
    for i, row in enumerate(rows):
        t = float(row["time_ms"])
        label = row["label"]
        score = float(row.get("score") or 0)
        if (
            not isfinite(score)
            or not 0 <= score <= 1
            or label not in (*GESTURES, UNKNOWN, NO_HAND)
        ):
            raise ValueError(
                "Expected a supported pose, Unknown or No hand and score in [0,1]"
            )
        if (
            last is not None
            and (t <= last or t - last > gate.max_gap_ms)
            or label not in GESTURES
        ):
            previous = None
            support.clear()
            window.clear()
        dt = 0 if last is None else t - last
        last = t
        if label not in GESTURES:
            labels = [] if label == NO_HAND else [UNKNOWN]
        else:
            count = count + 1 if previous == label else 1
            previous = label
            window.append(label)
            ready = count >= 3
            if method == "vote":
                ready = window.count(label) >= 4
            if method == "ema":
                alpha = 1 - exp(-max(1, dt) * (0.5 + 0.5 * score) / 100)
                for key in support:
                    support[key] *= 1 - alpha
                support[label] += alpha
                ready = ready and support[label] >= 0.72
            if method == "adaptive":
                gate.hold_ms = hold * (1.3 - 0.6 * score)
            if method == "evidence":
                if count == 1:
                    support.clear()
                else:
                    support[label] += dt * (0.5 + 0.5 * score)
                # The gate still requires one observed interval after crossing.
                ready = ready and support[label] >= hold
                gate.hold_ms = 1
            labels = [label if ready else UNKNOWN]
        event = gate.update(labels, t)
        if event:
            events.append((i, event))
    return events


def evaluate(streams, method, hold=450, release=350):
    latencies = []
    extra = misses = targets = 0
    duration = 0
    for name, rows in streams:
        if len(rows) < 2:
            raise ValueError("Need at least two frames per session")
        duration += float(rows[-1]["time_ms"]) - float(rows[0]["time_ms"])
        emitted = dict(replay(rows, method, hold, release))
        start = None
        for i, row in enumerate(rows):
            expected = row["expected"]
            if expected and expected not in GESTURES:
                raise ValueError(f"Invalid intended pose in {name}")
            if expected and (i == 0 or expected != rows[i - 1]["expected"]):
                targets += 1
                start = float(row["time_ms"])
            if not expected:
                start = None
            if i in emitted:
                if emitted[i] == expected and start is not None:
                    latencies.append(float(row["time_ms"]) - start)
                    start = None
                else:
                    extra += 1
    if duration <= 0:
        raise ValueError("Invalid session length")
    misses = targets - len(latencies)
    return dict(
        targets=targets,
        missed=misses,
        unintended=extra,
        unintended_per_min=60000 * extra / duration,
        median_ms=float(np.median(latencies)) if latencies else None,
        p95_ms=float(np.percentile(latencies, 95)) if latencies else None,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("streams", nargs="*", type=Path)
    cli.add_argument("--output", type=Path, default=Path("private/transitions.json"))
    cli.add_argument("--hold-ms", type=int, default=450)
    cli.add_argument("--release-ms", type=int, default=350)
    args = cli.parse_args()
    streams = []
    for path in args.streams:
        with path.open(newline="", encoding="utf-8-sig") as file:
            streams.append((path.name, list(csv.DictReader(file))))
    streams = streams or list(scenarios())
    report = {
        "source": "annotated input" if args.streams else "synthetic software fixtures",
        "results": {
            m: evaluate(streams, m, args.hold_ms, args.release_ms) for m in METHODS
        },
    }
    if args.output.suffix != ".json" or args.output in args.streams:
        cli.error("Choose a separate JSON output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False)
    args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
