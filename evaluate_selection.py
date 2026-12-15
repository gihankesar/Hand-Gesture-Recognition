"""Describe paired local RMS under fixed and tilt-selected views."""

import argparse
import csv
import math

import numpy as np

from gesture.views import MODES, preferred


def paired_errors(rows, target_only=False):
    pairs = {}
    for row in rows:
        if row["valid"] != "1" or (target_only and row["target_ok"] != "1"):
            continue
        key = row["condition"], row["elapsed_s"], row["hand"]
        pair = pairs.setdefault(key, {})
        mode = row["mode"]
        if mode in pair:
            raise ValueError(f"Duplicate view for {key}")
        pair[mode] = row
    for pair in pairs.values():
        if not all(mode in pair for mode in MODES):
            continue
        try:
            angle = float(pair["image3d"]["tilt_deg"])
            if not 0 <= angle <= 90:
                continue
            values = [float(pair[m]["local_rms"]) for m in (*MODES, preferred(angle))]
        except (ValueError, TypeError, KeyError):
            continue
        if all(math.isfinite(x) and x >= 0 for x in values):
            yield pair["image3d"]["condition"], angle, values


def compare(rows, target_only=False):
    errors = [v for _, _, v in paired_errors(rows, target_only)]
    if not errors:
        raise ValueError("No usable pairs")
    return len(errors), np.mean(errors, axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    args = parser.parse_args()
    with open(args.csv, encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    for target_only in (False, True):
        count, means = compare(rows, target_only)
        print(
            f"{count} pairs, target only={target_only}, mean local RMS",
            {m: round(float(v), 5) for m, v in zip((*MODES, "auto"), means)},
        )
    for condition in dict.fromkeys(row["condition"] for row in rows):
        angles = [a for name, a, _ in paired_errors(rows) if name == condition]
        if angles:
            switched = sum(preferred(a) == "world3d" for a in angles)
            print(
                f"{condition} | Image3D tilt {np.mean(angles):.1f} deg | World3D selected {switched}/{len(angles)}"
            )
