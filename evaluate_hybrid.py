"""Grouped, offline validation. Use --legacy for the shipped two-pose CSV."""

import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

from evaluate_probability import ProbabilisticClassifier
from gesture.adaptive import AdaptiveClassifier
from gesture.decisions import decide, guard_palm
from gesture.learning import (
    ALGORITHMS,
    FAMILIES,
    REPRESENTATIONS,
    Settings,
    save_model,
    train,
)
from gesture.preferences import atomic_text
from gesture.rules import UNKNOWN
from gesture.samples import folds, legacy_samples, raw_samples


def metrics(actual, predicted):
    """Keep abstentions in the confusion matrix and known-class denominators."""
    known = sorted(set(actual) - {UNKNOWN})
    # A partial session may lack a class the rule engine can still predict.
    # Keep these mistakes in the denominator, even with zero true support.
    labels = sorted((set(actual) | set(predicted)) - {UNKNOWN}) + [UNKNOWN]
    matrix = confusion_matrix(actual, predicted, labels=labels)
    p, r, f, n = (
        precision_recall_fscore_support(
            actual, predicted, labels=known, zero_division=0
        )
        if known
        else ([], [], [], [])
    )
    positives = matrix[:-1].sum()
    negatives = matrix[-1].sum()
    return dict(
        labels=labels,
        confusion=matrix.tolist(),
        correct=int(matrix.trace()),
        accuracy=float(matrix.trace() / matrix.sum()),
        known_accuracy=float(matrix[:-1, :-1].trace() / positives)
        if positives
        else None,
        rejected_known=int(matrix[:-1, -1].sum()),
        unknown_count=int(negatives),
        unknown_recall=float(matrix[-1, -1] / negatives) if negatives else None,
        false_accepts=int(matrix[-1, :-1].sum()) if negatives else None,
        false_accept_rate=float(matrix[-1, :-1].sum() / negatives)
        if negatives
        else None,
        precision=float(p.mean()) if known else None,
        recall=float(r.mean()) if known else None,
        f1=float(f.mean()) if known else None,
        by_class={
            name: dict(
                precision=float(p[i]),
                recall=float(r[i]),
                f1=float(f[i]),
                support=int(n[i]),
            )
            for i, name in enumerate(known)
        },
    )


def thumb_arrays(samples):
    x = np.stack([s.views.image3d.vector("thumb") for s in samples])
    y = np.array([1 if s.label == "Open Palm" else -1 for s in samples])
    theta = np.array([s.views.image3d.features.palm_orientation for s in samples])
    return x, y, theta


def thumb_predictor(samples, method, margin):
    x, y, theta = thumb_arrays(samples)
    if method == "adaptive":
        model = AdaptiveClassifier.from_arrays(x, y, theta, margin=margin)
        return lambda views: model.classify(views.image3d.features)
    model = ProbabilisticClassifier(x, y, theta)

    def predict(views):
        score = model.score(
            views.image3d.vector("thumb"), views.image3d.features.palm_orientation
        )
        if abs(score) <= margin:
            return UNKNOWN
        return "Open Palm" if score > 0 else "Four Fingers"

    return predict


def evaluate(samples, build):
    actual, predicted, times, held_out = [], [], [], []
    conditions = {"orientation": {}, "distance": {}}
    for training, validation in folds(samples):
        predict = build(training)
        correct = 0
        for sample in validation:
            start = perf_counter_ns()
            label = predict(sample.views)
            times.append((perf_counter_ns() - start) / 1e6)
            predicted.append(label)
            actual.append(sample.label)
            for key, groups in conditions.items():
                y, guess = groups.setdefault(getattr(sample, key), ([], []))
                y.append(sample.label)
                guess.append(label)
            correct += label == sample.label
        held_out.append(
            dict(
                group=validation[0].group,
                train=len(training),
                test=len(validation),
                correct=correct,
                metrics=metrics(
                    actual[-len(validation) :], predicted[-len(validation) :]
                ),
            )
        )
    return dict(
        **metrics(actual, predicted),
        folds=held_out,
        conditions={
            key: {name: metrics(y, guess) for name, (y, guess) in groups.items()}
            for key, groups in conditions.items()
        },
        mean_ms=float(np.mean(times)),
        p99_ms=float(np.percentile(times, 99)),
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
    )


def palm_check(samples, margin):
    """Four Fingers is a specific negative control for the Open Palm message."""
    result = {}
    for mode in ("image3d", "world3d"):
        for guarded in (False, True):
            counts = {"true_palm": 0, "false_palm": 0}
            for training, validation in folds(samples):
                adaptive = (
                    AdaptiveClassifier.from_arrays(
                        *thumb_arrays(training), margin=margin
                    )
                    if guarded
                    else None
                )
                for sample in validation:
                    rule = decide(sample.views, mode=mode)
                    d = guard_palm(rule, sample.views, adaptive)
                    if d.label == "Open Palm":
                        counts[
                            "true_palm" if sample.label == "Open Palm" else "false_palm"
                        ] += 1
            name = mode + ("/guarded" if guarded else "/rules")
            result[name] = counts
            print(name, counts)
    return result


def experiments(samples, legacy, settings, rule_geometry="image3d"):
    results = {}

    def run(name, build):
        result = evaluate(samples, build)
        results[name] = result
        print(
            f"{name:42s} {result['correct']:4d}/{len(samples)}  macro F1 {result['f1']:.3f}  "
            f"known rejected {result['rejected_known']:3d}  median {result['median_ms']:.3f} ms"
        )

    if legacy:
        for method in ("adaptive", "probability"):
            run(
                method,
                lambda training: thumb_predictor(training, method, settings[0].margin),
            )
    else:
        for mode in ("image3d", "world3d", "auto"):
            run(
                "rules/" + mode,
                lambda training: lambda views: decide(views, mode=mode).label,
            )
    for config in settings:
        name = "/".join([config.algorithm, config.mode, config.kind])
        for policy in ["model"] if legacy else ["model", "agreement"]:

            def build(training):
                model = train(training, config)
                return lambda views: decide(views, model, policy, rule_geometry).label

            run(name + "/" + policy, build)
    return results


def plot_comparison(results, path):
    """File output only. Studio runs this in its independent analysis process."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    labels = list(results)
    fig = Figure(figsize=(10, max(3, 1 + len(labels) * 0.33)), layout="constrained")
    ax = fig.subplots()
    y = np.arange(len(labels))
    for offset, key, color in [(-0.18, "accuracy", "#00675d"), (0.18, "f1", "#3673ad")]:
        ax.barh(
            y + offset,
            [results[name][key] for name in labels],
            height=0.32,
            label=key,
            color=color,
        )
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig).print_png(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--plot", type=Path, help="Write a comparison chart to a PNG")
    parser.add_argument(
        "--algorithms", choices=ALGORITHMS, nargs="+", default=ALGORITHMS
    )
    parser.add_argument(
        "--modes", choices=REPRESENTATIONS, nargs="+", default=REPRESENTATIONS
    )
    parser.add_argument("--features", choices=FAMILIES, nargs="+")
    parser.add_argument(
        "--rule-geometry", choices=["image3d", "world3d", "auto"], default="image3d"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--neighbors", type=int, default=5)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--report", type=Path, default=Path("private/comparison.json"))
    parser.add_argument(
        "--save-model",
        type=Path,
        help="Refit one raw-data configuration after validation",
    )
    args = parser.parse_args()
    kinds = args.features or (
        ["thumb", "geometry"] if args.legacy else ["geometry", "local", "hybrid"]
    )
    if args.legacy and (len(args.paths) != 1 or set(kinds) - {"thumb", "geometry"}):
        parser.error("One v2 CSV with thumb or geometry features required")
    if (
        args.report.resolve() in {p.resolve() for p in args.paths}
        or args.report.suffix.lower() != ".json"
    ):
        parser.error("Provide a separate .json report path")
    if args.plot and (
        args.plot.suffix.lower() != ".png"
        or args.plot.resolve() in {p.resolve() for p in args.paths}
    ):
        parser.error("Choose a separate PNG file")
    try:
        settings = [
            Settings(
                a, m, k, args.margin, args.seed, args.c, args.neighbors, args.trees
            )
            for a, m, k in product(args.algorithms, args.modes, kinds)
        ]
        if args.save_model and (
            len(settings) != 1 or args.legacy or args.save_model.suffix != ".joblib"
        ):
            parser.error("Select one raw configuration and a .joblib destination")
        samples, grouping, dropped = (
            legacy_samples(args.paths[0]) if args.legacy else raw_samples(args.paths)
        )
        print(
            f"{len(samples)} complete pairs, {dropped} excluded. Hold out one {grouping} at a time."
        )
        if not any(s.label == UNKNOWN for s in samples):
            print("No Unknown examples. False acceptance cannot be estimated.")
        with threadpool_limits(limits=1):
            results = experiments(samples, args.legacy, settings, args.rule_geometry)
            report = dict(
                grouping=grouping,
                rule_geometry=args.rule_geometry,
                complete=len(samples),
                excluded=dropped,
                settings=[asdict(s) for s in settings],
                results=results,
            )
            if args.legacy:
                report["open_palm_check"] = palm_check(samples, args.margin)
            atomic_text(
                args.report, json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
            if args.plot:
                plot_comparison(results, args.plot)
            if args.save_model:
                save_model(train(samples, settings[0]), args.save_model)
                print("Refitted on all known development examples:", args.save_model)
    except (ValueError, TypeError, SyntaxError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
