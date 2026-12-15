"""Compare personal lessons across visits or anonymous people locally."""

import argparse
import json
from pathlib import Path

from gesture.personal import Lesson, validate
from gesture.preferences import atomic_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lessons", nargs="+", type=Path)
    parser.add_argument(
        "--report", type=Path, default=Path("private/personal-validation.json")
    )
    args = parser.parse_args()
    if args.report.suffix != ".json" or args.report.exists():
        parser.error("Choose a new JSON report path")
    try:
        report = validate([Lesson.read(path) for path in args.lessons])
        atomic_text(args.report, json.dumps(report, indent=2, allow_nan=False))
        print(f"Held out by {report['grouping']}. Results in {args.report}")
    except (KeyError, TypeError, OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
