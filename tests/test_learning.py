"""Small synthetic tests for fitting and persistence, plus real v2 replay."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from fixtures_hybrid import hand
from gesture.records import Guide
from gesture.rules import GESTURES, UNKNOWN
from gesture.samples import Sample, folds, legacy_samples, raw_samples

try:
    import sklearn
except ImportError:
    sklearn = None
else:
    from evaluate_hybrid import evaluate, metrics, thumb_predictor, main
    from gesture.learning import (
        ALGORITHMS,
        Model,
        Settings,
        load_model,
        save_model,
        train,
    )


def samples():
    return [
        Sample(label, hand(i).views(), group)
        for group in ["P01", "P02"]
        for i, label in enumerate([*GESTURES, UNKNOWN])
    ]


class SplitTests(unittest.TestCase):
    def test_whole_groups_and_unknown(self):
        data = samples()
        for training, test in folds(data):
            self.assertFalse({s.group for s in training} & {s.group for s in test})
            self.assertNotIn(UNKNOWN, [s.label for s in training])
            self.assertIn(UNKNOWN, [s.label for s in test])
        with self.assertRaises(ValueError):
            list(folds(data[:6]))
        with self.assertRaisesRegex(ValueError, "missing a class"):
            list(folds(data[1:]))

    def test_raw_hierarchy_and_invalid_pair_exclusion(self):
        with TemporaryDirectory() as folder:
            paths = []
            for participant, session in [("P1", "S1"), ("P1", "S2"), ("P2", "S1")]:
                paths.append(Path(folder) / f"{participant}{session}.jsonl")
                guide = Guide(paths[-1], participant, session)
                guide.capture([hand()])
            from dataclasses import replace

            guide.capture([replace(hand(), world=None)])
            self.assertEqual(raw_samples(paths[:2])[1], "session")
            data, grouping, dropped = raw_samples(paths)
            self.assertEqual((grouping, dropped), ("participant", 1))
            self.assertEqual([s.group for s in data], ["P1", "P1", "P2"])


@unittest.skipUnless(sklearn, "Install requirements-experimental.txt")
class LearningTests(unittest.TestCase):
    def test_estimators_and_scaler(self):
        training, test = next(folds(samples()))
        for name in ALGORITHMS:
            config = Settings(name, "paired", "hybrid", trees=4)
            model = train(training, config)
            self.assertIn(model.predict(test[0].views).label, (*GESTURES, UNKNOWN))
            scaler = model.estimators[0][0]
            self.assertEqual(scaler.n_samples_seen_, len(training))
            self.assertEqual(scaler.n_features_in_, 156)
        with self.assertRaises(ValueError):
            train(training, Settings("knn", neighbors=99))

    def test_round_trip(self):
        data = samples()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model.joblib"
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                save_model(train(data[:2], Settings()), path)
            model = train(data, Settings(mode="consensus", kind="local"))
            save_model(model, path)
            restored = load_model(path)
            for s in data:
                self.assertEqual(model.predict(s.views), restored.predict(s.views))
            with self.assertRaises(FileExistsError):
                save_model(model, path)
            path.write_bytes(b'{"schema":"outdated"}\n')
            with self.assertRaisesRegex(ValueError, "schema"):
                load_model(path)

    def test_rejection_and_weighted_conflict(self):
        data = samples()
        model = train(data, Settings(mode="consensus"))
        views = data[0].views
        a, b = np.array([0.95, 0.05, 0, 0, 0]), np.array([0.35, 0.65, 0, 0, 0])
        with patch("gesture.learning.scores", side_effect=[a, b]):
            self.assertEqual(model.predict(views).label, UNKNOWN)
        weighted = Model(Settings(mode="weighted"), model.estimators)
        with patch("gesture.learning.scores", side_effect=[a, b]):
            decision = weighted.predict(views)
            self.assertTrue(decision.conflict)
            self.assertEqual(decision.label, weighted.classes[0])
        with patch(
            "gesture.learning.scores", return_value=np.array([0.51, 0.49, 0, 0, 0])
        ):
            self.assertEqual(weighted.predict(views).label, UNKNOWN)

    def test_metrics_denominators(self):
        m = metrics(
            ["A", "B", "B", UNKNOWN, UNKNOWN], ["A", "A", UNKNOWN, "B", UNKNOWN]
        )
        self.assertEqual(m["confusion"], [[1, 0, 0], [1, 0, 1], [0, 1, 1]])
        self.assertEqual(m["false_accepts"], 1)
        self.assertEqual(m["rejected_known"], 1)
        self.assertAlmostEqual(m["known_accuracy"], 1 / 3)
        self.assertIsNone(metrics(["A", "B"], ["A", UNKNOWN])["unknown_recall"])

    def test_unsupported_prediction_counts_as_error(self):
        result = metrics(["A", "B", UNKNOWN], ["A", "C", "D"])
        self.assertEqual(result["accuracy"], 1 / 3)
        self.assertEqual(result["known_accuracy"], 0.5)
        self.assertEqual(result["false_accepts"], 1)

    def test_recorded_benchmarks(self):
        path = (
            Path(__file__).parents[1] / "datasets/gesture_v2_20261209_155757_864396.csv"
        )
        data, grouping, excluded = legacy_samples(path)
        self.assertEqual((len(data), grouping, excluded), (60, "condition", 0))
        for method, count in [("adaptive", 55), ("probability", 48)]:
            result = evaluate(data, lambda t: thumb_predictor(t, method, 0))
            self.assertEqual(result["correct"], count)
            self.assertEqual(len(result["folds"]), 6)

    def test_recorded_palm_veto(self):
        from evaluate_hybrid import palm_check

        path = (
            Path(__file__).parents[1] / "datasets/gesture_v2_20261209_155757_864396.csv"
        )
        with patch("builtins.print"):
            counts = palm_check(legacy_samples(path)[0], 0.2)
        self.assertEqual(counts["image3d/rules"], dict(true_palm=30, false_palm=30))
        self.assertEqual(counts["image3d/guarded"], dict(true_palm=24, false_palm=0))
        self.assertEqual(counts["world3d/rules"], dict(true_palm=10, false_palm=4))

    def test_full_cli_raw_fixture(self):
        with TemporaryDirectory() as folder:
            paths = []
            for participant in ("P01", "P02"):
                path = Path(folder) / (participant + ".jsonl")
                paths.append(str(path))
                guide = Guide(path, participant, "S01", 1)
                for _ in guide.plan:
                    guide.capture([hand(guide.index // 6)])
            dest = Path(folder) / "demo.joblib"
            report = Path(folder) / "result.json"
            with (
                patch(
                    "sys.argv",
                    [
                        "evaluate_hybrid.py",
                        *paths,
                        "--algorithms",
                        "logistic",
                        "--features",
                        "local",
                        "--modes",
                        "world3d",
                        "--report",
                        str(report),
                        "--save-model",
                        str(dest),
                    ],
                ),
                patch("builtins.print"),
            ):
                main()
            self.assertEqual(set(load_model(dest).classes), set(GESTURES))
            output = json.loads(report.read_text())
            self.assertEqual(output["grouping"], "participant")
            self.assertEqual(len(output["results"]), 5)
