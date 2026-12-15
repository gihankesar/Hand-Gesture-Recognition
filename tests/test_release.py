"""Small release checks using a temporary video and an isolated Tk process."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from gesture.config import add_options, configure
from gesture.calibration import Calibration


class ReleaseChecks(unittest.TestCase):
    def test_profile_reuse(self):
        parser = argparse.ArgumentParser()
        add_options(parser)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            profile = Calibration("auto", 777, 400)
            profile.save(path)
            args = parser.parse_args(["--profile", str(path), "--rules-only"])
            engine, _ = configure(args)
            self.assertEqual(Calibration.current(engine), profile)
            path.write_text("[]")
            with self.assertRaisesRegex(ValueError, "calibration"):
                configure(args)

    @unittest.skipUnless(
        importlib.util.find_spec("psutil"), "Requires experimental dependencies"
    )
    @unittest.skipIf(
        sys.platform.startswith("linux") and not os.environ.get("DISPLAY"),
        "Tk requires a display",
    )
    def test_pipeline_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "trial.avi"
            writer = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (160, 120)
            )
            self.assertTrue(writer.isOpened())
            for _ in range(5):
                writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
            writer.release()
            target = Path(tmp) / "metrics.json"
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).parents[1] / "benchmark_release.py"),
                    str(video),
                    "--report",
                    str(target),
                ],
                check=True,
                capture_output=True,
                timeout=60,
            )
            result = json.loads(target.read_text())
            self.assertEqual(result["frames"], 5)
            self.assertEqual(result["event_times_ms"], [])
            for values in result["stages_ms"].values():
                self.assertGreaterEqual(values["p99"], values["median"])
