import argparse
import csv
from collections import Counter
import numpy as np

from gesture.adaptive import FEATURES, fit


def evaluate(rows, k, margin):
    x = np.array([[float(r[f]) for f in FEATURES] for r in rows])
    y = np.array([1 if r["gesture"] == "Open Palm" else -1 for r in rows])
    theta = np.array([float(r["palm_orientation"]) for r in rows])
    groups = [(r["rotation"], r["distance"]) for r in rows]
    for adaptive in (False, True):
        for continuous in (False, True):
            counts = Counter()
            by = Counter()
            for group in sorted(set(groups)):
                train = np.array([i for i, g in enumerate(groups) if g != group])
                test = [i for i, g in enumerate(groups) if g == group]
                for i in test:
                    idx = train
                    if adaptive:
                        # Equal representation of both gestures in local training.
                        idx = np.concatenate(
                            [
                                a[
                                    np.argsort(abs(theta[a] - theta[i]), kind="stable")[
                                        : k // 2
                                    ]
                                ]
                                for label in (1, -1)
                                for a in [train[y[train] == label]]
                            ]
                        )
                    if len(set(y[idx])) < 2:
                        raise ValueError("Both classes required in training")
                    t, s, sd, w = fit(x[idx], y[idx])
                    z = s * (x[i] - t) / sd
                    score = float(w @ (np.tanh(z) if continuous else np.sign(z)))
                    pred = 1 if score > margin else -1 if score < -margin else 0
                    status = (
                        "correct"
                        if pred == y[i]
                        else "unknown"
                        if pred == 0
                        else "wrong"
                    )
                    counts[status] += 1
                    by[(group[0], status)] += 1
            n = len(rows)
            c = counts["correct"]
            wrong = counts["wrong"]
            unknown = counts["unknown"]
            print(
                f"{'Adaptive' if adaptive else 'Fixed':8} {'continuous' if continuous else 'binary':10}: {c}/{n} correct ({100 * c / n:.1f}%), {wrong} wrong, {unknown} unknown; coverage {(c + wrong) / n:.1%}"
            )
            print(
                "  by rotation:",
                " | ".join(
                    f"{a}: {by[a, 'correct']} correct, {by[a, 'wrong']} wrong, {by[a, 'unknown']} unknown"
                    for a in ("0", "45", "90")
                ),
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv_path")
    p.add_argument("--neighbors", type=int, default=20)
    p.add_argument("--margin", type=float, default=0.0)
    args = p.parse_args()
    if args.neighbors < 2 or args.neighbors % 2 or not 0 <= args.margin < 1:
        p.error("neighbors must be positive even >=2; margin must be in [0,1)")
    with open(args.csv_path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    print("Rows:", len(rows), "Captures:", len({r["sample_id"] for r in rows}))
    for mode in ("image3d", "world3d"):
        selected = [
            r
            for r in rows
            if r["geometry"] == mode
            and r["valid"] == "1"
            and r["palm_orientation"]
            and r["gesture"] in ("Open Palm", "Four Fingers")
        ]
        print("\n" + mode, "valid:", len(selected))
        evaluate(selected, args.neighbors, args.margin)


if __name__ == "__main__":
    main()
