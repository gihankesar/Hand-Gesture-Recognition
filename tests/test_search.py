import importlib.util
import unittest
from unittest.mock import patch

from gesture.config import TRAINING
from gesture.samples import legacy_samples, folds


@unittest.skipUnless(
    importlib.util.find_spec("sklearn") and importlib.util.find_spec("psutil"),
    "Experimental packages",
)
class SearchTests(unittest.TestCase):
    def test_bounds(self):
        from run_experiments import Trial, search

        for opts in (
            dict(top=-1),
            dict(trees=5000),
            dict(radius=4),
            dict(view="consensus", top=1),
        ):
            with self.assertRaises(ValueError):
                Trial(**opts)
        with self.assertRaises(ValueError):
            search([], [Trial()] * 33)

    def test_held_out_grid(self):
        from run_experiments import Trial, search, subset

        rows = legacy_samples(TRAINING)[0]
        train, test = next(folds(rows))
        reduced = subset(train, 0.25, 42)
        self.assertFalse({s.group for s in reduced} & {s.group for s in test})
        self.assertEqual(len(reduced), 12)
        with patch("builtins.print"):
            results = search(
                rows,
                [
                    Trial(view="route"),
                    Trial(view="mixture"),
                    Trial(radius=1.2),
                    Trial(top=5),
                ],
            )
        first = next(iter(results.values()))
        self.assertEqual(first["f1"], max(v["f1"] for v in results.values()))
        self.assertEqual(first["learning_curve_macro_f1"]["1.0"], first["f1"])
        for value in results.values():
            self.assertEqual(sum(f["test"] for f in value["folds"]), 60)
            self.assertTrue(all(f["test"] == 10 for f in value["folds"]))
            self.assertGreater(value["fit_process_rss_mib"], 0)
