"""Grouped offline trajectory evaluation. No clips or templates are uploaded."""

import argparse
import json
from pathlib import Path

from evaluate_hybrid import evaluate
from gesture.motion import nearest, read_clips
from gesture.preferences import atomic_text
from gesture.samples import Sample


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
    return dict(
        grouping="participant" if by_person else "session",
        complete=len(samples),
        excluded=len(all_clips) - len(samples),
        limit=limit,
        results={"DTW": evaluate(samples, lambda training: nearest(training, limit))},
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
