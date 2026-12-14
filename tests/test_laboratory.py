import argparse
import importlib.util
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np

from desktop.laboratory import analyze, matrix, summary
from gesture.config import configure, add_options, TRAINING
from gesture.rules import UNKNOWN


class Fallback(unittest.TestCase):
    def test_missing_model_in_gui(self):
        parser = argparse.ArgumentParser()
        add_options(parser)
        args = parser.parse_args(["--model", "non-existent-model.joblib"])
        args.developer = False
        engine, description = configure(args)
        self.assertIsNone(engine.model)
        self.assertTrue(description.startswith("Fallback"))


@unittest.skipUnless(
    importlib.util.find_spec("sklearn"), "Install experimental dependencies"
)
class Validation(unittest.TestCase):
    def test_orientation_uses_one_vote(self):
        from dataclasses import replace
        from gesture.learning import Settings, train
        from gesture.samples import legacy_samples

        samples, _, _ = legacy_samples(TRAINING)
        model = train(samples, Settings("boost", "orientation", trees=3))
        views = samples[0].views
        with patch(
            "gesture.learning.scores", return_value=np.array([0.8, 0.2])
        ) as scores:
            for angle, i in [(10, 0), (65, 1)]:
                view = replace(
                    views.image3d,
                    features=replace(views.image3d.features, palm_orientation=angle),
                )
                model.predict(replace(views, image3d=view))
                self.assertIs(scores.call_args.args[0], model.estimators[i])
            self.assertEqual(scores.call_count, 2)

    def test_analysis_process_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "run"
            opts = {
                "Data": "V2 CSV",
                "Algorithm": "logistic",
                "View": "orientation",
                "Features": "geometry",
                "C": "1",
                "K": "5",
                "Margin": "0.2",
                "Seed": "42",
                "Trees": "5",
            }
            report = analyze([TRAINING], opts, folder, Event())
            self.assertEqual(report["complete"], 60)
            self.assertTrue(
                (folder / "comparison.png").read_bytes().startswith(b"\x89PNG")
            )
            self.assertIn("logistic", summary(report))
            result = report["results"]["logistic/orientation/geometry/model"]
            self.assertIn("unavailable", matrix(result))
            self.assertEqual(set(result["conditions"]), {"orientation", "distance"})
            with self.assertRaises(ValueError):
                analyze([TRAINING], opts, folder, Event(), True)
            stop = Event()
            stop.set()
            with self.assertRaisesRegex(ValueError, "cancelled"):
                analyze([TRAINING], opts, folder.parent / "cancel", stop)

    def test_unknown_only_condition(self):
        from evaluate_hybrid import metrics

        result = metrics([UNKNOWN, UNKNOWN], ["Open Palm", UNKNOWN])
        self.assertEqual(result["false_accept_rate"], 0.5)
        self.assertIsNone(result["precision"])
