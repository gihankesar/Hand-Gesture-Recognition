"""Grouped offline trajectory evaluation. No clips or templates are uploaded."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from evaluate_hybrid import evaluate
from gesture.movement import signature, direction
from gesture.rules import UNKNOWN
from gesture.motion import nearest, read_clips
from gesture.preferences import atomic_text
from gesture.samples import Sample


def temporal(training, limit, consensus):
    # Fit one training fold. A classifier vote can only name a supported class.
    clf = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
    )
    clf.fit([s.views[1] for s in training], [s.label for s in training])
    match = nearest([Sample(s.label, s.views[0], s.group) for s in training], limit)

    def predict(item):
        path, features = item
        scores = clf.predict_proba(features[None, :])[0]
        label = str(clf.classes_[np.argmax(scores)])
        if np.diff(np.sort(scores)[-2:])[0] <= 0.2 or direction(path) != label:
            return UNKNOWN
        return label if not consensus or match(path) == label else UNKNOWN

    return predict


def compare(paths, limit):
    all_clips = list(read_clips(paths))
    clips = [c for c in all_clips if c.path is not None]
    by_person = len({c.participant for c in clips}) > 1
    samples = [
        Sample(
            c.condition[0],
            c.path,
            c.participant if by_person else c.participant + "/" + c.session,
            str(c.condition[1]),
            c.condition[2],
        )
        for c in clips
    ]
    combined = [
        Sample(
            s.label,
            (c.path, signature(c.path, c.row["time_ms"], c.tilt)),
            s.group,
            s.orientation,
            s.distance,
        )
        for s, c in zip(samples, clips)
    ]
    return dict(
        grouping="participant" if by_person else "session",
        complete=len(samples),
        excluded=len(all_clips) - len(samples),
        limit=limit,
        results={
            "DTW": evaluate(samples, lambda training: nearest(training, limit)),
            "Temporal logistic": evaluate(
                combined, lambda train: temporal(train, limit, False)
            ),
            "Temporal and DTW agreement": evaluate(
                combined, lambda train: temporal(train, limit, True)
            ),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument(
        "--limit", type=float, default=0.25, help="Experimental distance cutoff"
    )
    parser.add_argument("--report", type=Path, default=Path("private/motion.json"))
    args = parser.parse_args()
    try:
        if args.report.suffix.lower() != ".json" or args.report.resolve() in {
            p.resolve() for p in args.paths
        }:
            raise ValueError("Choose a separate JSON report")
        report = compare(args.paths, args.limit)
        atomic_text(args.report, json.dumps(report, allow_nan=False, indent=2))
        print(
            f"Evaluated {report['complete']} clips, held out by {report['grouping']}. See {args.report}"
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
