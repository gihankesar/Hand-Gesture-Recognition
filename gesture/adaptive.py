"""Experimental two-class Image3D thumb classifier."""

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

FEATURES = (
    "thumb_ip",
    "thumb_direction",
    "thumb_reference_angle",
    "thumb_palm_gap",
    "thumb_index_gap",
)


def fit(x, y):
    thresholds, signs, weights = [], [], []
    for col in x.T:
        u = np.unique(col)
        candidates = np.r_[u[0] - 1, (u[:-1] + u[1:]) / 2, u[-1] + 1]
        best = (-1, 0, 1)
        for t in candidates:
            for sign in (1, -1):
                pred = sign * (col - t) >= 0
                acc = (np.mean(pred[y == 1]) + np.mean(~pred[y == -1])) / 2
                if acc > best[0]:
                    best = (acc, t, sign)
        a, t, s = best
        thresholds.append(t)
        signs.append(s)
        weights.append(max(0, 2 * a - 1))
    w = np.array(weights)
    if w.sum():
        w = w / w.sum()
    return np.array(thresholds), np.array(signs), np.maximum(x.std(axis=0), 1e-6), w


class AdaptiveClassifier:
    def __init__(self, csv_path, neighbors=20, margin=0.0):
        with Path(csv_path).open(newline="", encoding="utf-8-sig") as file:
            rows = [
                r
                for r in csv.DictReader(file)
                if r.get("geometry") == "image3d"
                and r.get("valid") == "1"
                and r.get("palm_orientation")
                and r.get("gesture") in ("Open Palm", "Four Fingers")
            ]
        if not rows:
            raise ValueError("No valid Image3D training samples in dataset")
        self._configure(
            [[float(r[f]) for f in FEATURES] for r in rows],
            [1 if r["gesture"] == "Open Palm" else -1 for r in rows],
            [float(r["palm_orientation"]) for r in rows],
            neighbors,
            margin,
        )

    @classmethod
    def from_arrays(cls, x, y, theta, neighbors=20, margin=0.0):
        """Construct from training-fold rows without re-reading the full CSV."""
        model = cls.__new__(cls)
        model._configure(x, y, theta, neighbors, margin)
        return model

    def _configure(self, x, y, theta, neighbors, margin):
        if neighbors < 2 or neighbors % 2 or not 0 <= margin < 1:
            raise ValueError("Require even neighbors >= 2 and 0 <= margin < 1")
        self.margin = margin
        self.neighbors = neighbors
        self.x = np.asarray(x, float)
        self.theta = np.asarray(theta, float)
        self.y = np.asarray(y)
        if (
            self.x.shape != (self.y.size, len(FEATURES))
            or self.y.shape != self.theta.shape
            or self.y.ndim != 1
            or not np.isin(self.y, (1, -1)).all()
        ):
            raise ValueError("Invalid training array shapes or labels")
        if not np.isfinite(self.x).all() or not np.isfinite(self.theta).all():
            raise ValueError("Non-finite training measurements")
        if any(np.sum(self.y == label) < neighbors // 2 for label in (1, -1)):
            raise ValueError("Insufficient training samples per gesture")
        self._profile = lru_cache(maxsize=512)(self._fit_profile)

    def _fit_profile(self, indices):
        idx = np.array(indices)
        return fit(self.x[idx], self.y[idx])

    def score(self, features):
        """Return signed score or None. Pass Image3D Features only."""
        if features is None:
            return None
        try:
            theta = float(features.palm_orientation)
            x = np.array([float(getattr(features, f)) for f in FEATURES])
        except (AttributeError, TypeError, ValueError):
            return None
        if not np.isfinite(theta) or not 0 <= theta <= 90 or not np.isfinite(x).all():
            return None
        indices = []
        for label in (1, -1):
            a = np.flatnonzero(self.y == label)
            indices.extend(
                a[
                    np.argsort(abs(self.theta[a] - theta), kind="stable")[
                        : self.neighbors // 2
                    ]
                ]
            )
        t, s, sd, w = self._profile(tuple(sorted(indices)))
        return float(w @ np.tanh(s * (x - t) / sd))

    def classify(self, features):
        score = self.score(features)
        if score is None:
            return "Unknown"
        return (
            "Open Palm"
            if score > self.margin
            else "Four Fingers"
            if score < -self.margin
            else "Unknown"
        )


if __name__ == "__main__":
    import argparse
    from types import SimpleNamespace

    parser = argparse.ArgumentParser(
        description="Smoke-test adaptive classifier on training data"
    )
    parser.add_argument("csv_path")
    args = parser.parse_args()
    model = AdaptiveClassifier(args.csv_path)
    print(f"Loaded {len(model.y)} Image3D training samples")
    for label in (1, -1):
        i = np.flatnonzero(model.y == label)[0]
        f = SimpleNamespace(
            **dict(zip(FEATURES, model.x[i])), palm_orientation=model.theta[i]
        )
        print(
            f"Expected: {'Open Palm' if label == 1 else 'Four Fingers'}; predicted: {model.classify(f)}; score: {model.score(f):.4f}"
        )
    assert model.classify(None) == "Unknown"
    print("Smoke test complete (training examples, not independent accuracy).")
