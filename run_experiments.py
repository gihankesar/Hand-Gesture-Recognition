"""Bounded development search. Never installs or exports a live estimator."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import psutil
import sklearn
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from evaluate_hybrid import evaluate, plot_comparison
from gesture.learning import Settings, train, scores, gap
from gesture.preferences import atomic_text
from gesture.rules import UNKNOWN
from gesture.samples import legacy_samples, raw_samples

SCHEMA = "gesture.search/1"


@dataclass(frozen=True)
class Trial:
    algorithm: str = "logistic"
    view: str = "image3d"
    features: str = "geometry"
    margin: float = 0.2
    c: float = 1.0
    seed: int = 42
    top: int = 0
    radius: float = 0.0
    trees: int = 30

    def __post_init__(self):
        self.settings()
        if self.algorithm not in ("logistic", "neural", "boost", "forest", "svm"):
            raise ValueError("Unsupported estimator")
        if self.view not in (
            "image3d",
            "world3d",
            "paired",
            "route",
            "mixture",
            "orientation",
            "weighted",
            "consensus",
        ):
            raise ValueError("Unsupported representation")
        if (
            type(self.trees) is not int
            or not 1 <= self.trees <= 200
            or type(self.top) is not int
            or self.top < 0
            or type(self.seed) is not int
            or not 0 <= self.radius <= 3
        ):
            raise ValueError("Check search limits")
        if self.view in ("orientation", "weighted", "consensus") and (
            self.top or self.radius or self.algorithm == "neural"
        ):
            raise ValueError("Use standard estimators for this fusion setting")

    def settings(self):
        return Settings(
            "logistic" if self.algorithm == "neural" else self.algorithm,
            "image3d" if self.view in ("route", "mixture") else self.view,
            self.features,
            self.margin,
            self.seed,
            self.c,
            trees=self.trees,
        )


def defaults():
    return [
        *(Trial(c=c, margin=margin) for c in (0.1, 1.0, 10.0) for margin in (0.1, 0.3)),
        Trial(features="thumb"),
        Trial(top=5),
        Trial(radius=1.2),
        Trial(view="paired"),
        Trial(view="weighted"),
        Trial(view="orientation"),
        Trial(view="route"),
        Trial(view="mixture"),
        Trial("neural"),
        Trial("forest"),
        Trial("svm"),
        Trial("boost"),
    ]


def subset(rows, fraction, seed):
    """Subsample only known training examples, by class, using nested prefixes."""
    rng = np.random.default_rng(seed)
    selected = []
    for label in sorted({s.label for s in rows}):
        group = [s for s in rows if s.label == label]
        rng.shuffle(group)
        selected.extend(group[: max(1, int(len(group) * fraction))])
    return selected


def fit_expert(rows, trial, mode):
    x = np.stack([s.views.vector(mode, trial.features) for s in rows])
    y = np.array([s.label for s in rows])
    if x.ndim != 2 or x.shape[1] < trial.top:
        raise ValueError(
            "Feature count exceeds representation or raw coordinates unavailable"
        )
    steps = [StandardScaler()]
    if trial.top:
        steps.append(SelectKBest(k=trial.top))
    classifier = trial.settings().pipeline()[-1]
    if trial.algorithm == "neural":
        classifier = MLPClassifier(
            hidden_layer_sizes=(8,),
            solver="lbfgs",
            max_iter=500,
            random_state=trial.seed,
        )
    if trial.algorithm == "logistic":
        classifier = LogisticRegression(
            C=trial.c, max_iter=2000, random_state=trial.seed
        )
    model = make_pipeline(*steps, classifier).fit(x, y)
    bounds = {}
    if trial.radius:
        z = model[:-1].transform(x)
        for label in model.classes_:
            group = z[y == label]
            centre = group.mean(axis=0)
            spread = np.percentile(np.linalg.norm(group - centre, axis=1), 95)
            bounds[label] = (centre, max(0.001, spread) * trial.radius)

    def vote(views):
        vector = views.vector(mode, trial.features)
        if vector is None:
            return None
        result = scores(model, vector)
        if not np.isfinite(result).all():
            return None
        if bounds:
            centre, radius = bounds[model.classes_[np.argmax(result)]]
            if (
                np.linalg.norm(model[:-1].transform(vector[None, :])[0] - centre)
                > radius
            ):
                return None
        return result

    return vote


def predictor(rows, trial):
    if trial.view in ("orientation", "consensus", "weighted"):
        model = train(rows, trial.settings())
        return lambda views: model.predict(views).label
    modes = (
        ("image3d", "world3d") if trial.view in ("route", "mixture") else (trial.view,)
    )
    experts = [fit_expert(rows, trial, m) for m in modes]
    names = sorted({s.label for s in rows})

    def predict(views):
        votes = [expert(views) for expert in experts]
        if any(v is None for v in votes):
            return UNKNOWN
        result = votes[0]
        if len(votes) == 2:
            tilt = views.image3d.features.palm_orientation / 90
            weights = np.array(
                [gap(votes[0]) * (1 - 0.6 * tilt), gap(votes[1]) * (0.4 + 0.6 * tilt)]
            )
            if weights.sum() <= 0:
                return UNKNOWN
            if trial.view == "route":
                if abs(weights[0] - weights[1]) < 0.08 and np.argmax(
                    votes[0]
                ) != np.argmax(votes[1]):
                    return UNKNOWN
                result = votes[int(np.argmax(weights))]
            else:
                result = np.average(votes, axis=0, weights=weights)
        return names[np.argmax(result)] if gap(result) > trial.margin else UNKNOWN

    return predict


def search(samples, trials, curve=True):
    if (
        not 1 <= len(trials) <= 32
        or len(samples) > 12000
        or len({s.group for s in samples}) > 40
    ):
        raise ValueError(
            "Limit a run to 1–32 trials, 12,000 observations and 40 groups"
        )
    process = psutil.Process()
    results = {}
    for i, trial in enumerate(trials):
        start = perf_counter()
        memory = []

        def build(rows):
            predict = predictor(rows, trial)
            memory.append(process.memory_info().rss / 2**20)
            return predict

        result = evaluate(samples, build)
        result["fit_process_rss_mib"] = max(memory)
        result["elapsed_s"] = perf_counter() - start
        label = f"{i + 1:02} {trial.algorithm}/{trial.view}/{trial.features}"
        if trial.top:
            label += f" top {trial.top}"
        if trial.radius:
            label += f" radius {trial.radius}"
        result["configuration"] = asdict(trial)
        results[label] = result
        print(f"{label}   macro F1 {result['f1']:.3f}", flush=True)

    def objective(name):
        r = results[name]
        return (
            r["false_accept_rate"] or 0,
            -r["f1"],
            -r["known_accuracy"],
            r["p95_ms"],
        )

    ranking = sorted(results, key=objective)
    if curve:
        best = results[ranking[0]]
        chosen = Trial(**best["configuration"])
        points = {}
        for f in (0.25, 0.5, 0.75):
            result = evaluate(
                samples, lambda rows: predictor(subset(rows, f, chosen.seed), chosen)
            )
            points[str(f)] = result["f1"]
        best["learning_curve_macro_f1"] = {**points, "1.0": best["f1"]}
    return {key: results[key] for key in ranking}


def plot_curve(values, path):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=(6, 3), layout="constrained")
    ax = fig.subplots()
    ax.plot(
        [float(k) * 100 for k in values], list(values.values()), "o-", color="#00675d"
    )
    ax.set(
        xlabel="Training fold used (%)",
        ylabel="Held-out macro F1",
        ylim=(0, 1.05),
        title="Selected configuration · development data",
    )
    FigureCanvasAgg(fig).print_png(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    folder = args.report.parent
    try:
        if (
            args.report.suffix != ".json"
            or args.report.exists()
            or any(
                (folder / name).exists()
                for name in ("plan.json", "comparison.png", "curve.png")
            )
        ):
            raise ValueError("Choose a new run folder and a new JSON report")
        if args.report.name == "plan.json" or (args.legacy and len(args.paths) != 1):
            raise ValueError("Choose a separate output and use one CSV in legacy mode")
        trials = defaults()
        if args.plan:
            plan = json.loads(args.plan.read_text(encoding="utf8"))
            if plan.get("schema") != SCHEMA:
                raise ValueError("Unsupported experiment plan")
            trials = [Trial(**row) for row in plan["trials"]]
        if sum(p.stat().st_size for p in args.paths) > 64 * 1024**2:
            raise ValueError("Use a smaller dataset, up to 64 MiB")
        hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in args.paths]
        samples, grouping, excluded = (
            legacy_samples(args.paths[0]) if args.legacy else raw_samples(args.paths)
        )
        if args.legacy and any(t.features not in ("thumb", "geometry") for t in trials):
            raise ValueError("V2 supports only thumb or geometry")
        with threadpool_limits(1):
            results = search(samples, trials)
            plan = dict(schema=SCHEMA, trials=[asdict(t) for t in trials])
            report = dict(
                grouping=grouping,
                complete=len(samples),
                excluded=excluded,
                results=results,
                inputs=hashes,
                versions=dict(
                    python=platform.python_version(),
                    numpy=np.__version__,
                    sklearn=sklearn.__version__,
                ),
                ranking=list(results),
                development_only=True,
            )
            atomic_text(
                folder / "plan.json", json.dumps(plan, indent=2, allow_nan=False)
            )
            plot_comparison(results, folder / "comparison.png")
            plot_curve(
                next(iter(results.values()))["learning_curve_macro_f1"],
                folder / "curve.png",
            )
            atomic_text(args.report, json.dumps(report, indent=2, allow_nan=False))
    except (TypeError, ValueError, KeyError, OSError, AttributeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
