"""Mocked camera dry-run for the independent L2 collection entry point."""

import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from gesture.l2_collector import L2GuidedCollector
from hand_detector import parser, run_l2_collection


def landmarks():
    return [
        (index / 100, index / 200, index / 300)
        for index in range(21)
    ]


def result_for_physical_side(side):
    return SimpleNamespace(
        hand_landmarks=[landmarks()],
        hand_world_landmarks=[landmarks()],
        handedness=[[SimpleNamespace(category_name=side)]],
    )


class FakeCamera:
    def __init__(self):
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        return True, np.zeros((120, 160, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class FakeDetector:
    def __init__(self, results):
        self.results = iter(results)
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.closed = True

    def detect_for_video(self, _image, _timestamp):
        return next(self.results)


def test_mocked_camera_dry_run_checks_both_sides_and_saves_trial(tmp_path):
    args = parser().parse_args(
        [
            "--collect-l2",
            "--l2-participant-id", "P01",
            "--l2-session-id", "S01",
            "--l2-output", str(tmp_path / "capture.jsonl"),
            "--l2-seed", "23",
        ]
    )
    args.model = tmp_path / "model.task"
    args.model.write_bytes(b"fixture")
    schedule = L2GuidedCollector(
        participant_id=args.l2_participant_id,
        session_id=args.l2_session_id,
        output_path=str(args.l2_output),
        seed=args.l2_seed,
    )
    requested_trial = schedule.current_trial
    results = [
        result_for_physical_side("Left"),
        result_for_physical_side("Right"),
        result_for_physical_side(requested_trial.handedness),
        result_for_physical_side(requested_trial.handedness),
    ]
    detector = FakeDetector(results)
    camera = FakeCamera()

    class FakeVision:
        class RunningMode:
            VIDEO = "video"

        class HandLandmarker:
            @staticmethod
            def create_from_options(_options):
                return detector

        @staticmethod
        def HandLandmarkerOptions(**_kwargs):
            return object()

    fake_mp = SimpleNamespace(
        tasks=SimpleNamespace(
            BaseOptions=lambda **_kwargs: object(),
            vision=FakeVision,
        ),
        ImageFormat=SimpleNamespace(SRGB="srgb"),
        Image=lambda **_kwargs: object(),
    )

    output = StringIO()
    with (
        patch.dict("os.environ", {"DISPLAY": ":test"}),
        patch.object(cv2, "VideoCapture", return_value=camera),
        patch.object(cv2, "imshow"),
        patch.object(cv2, "waitKey", side_effect=[ord("l"), ord("r"), ord(" "), ord("q")]),
        patch.object(cv2, "destroyAllWindows"),
        redirect_stdout(output),
    ):
        status = run_l2_collection(args, cv2, fake_mp)

    records = [
        json.loads(line)
        for line in Path(args.l2_output).read_text(encoding="utf-8").splitlines()
    ]
    assert status == 0
    assert len(records) == 1
    assert records[0]["label"] == requested_trial.label
    assert records[0]["handedness"] == requested_trial.handedness
    assert records[0]["participant_id"] == "P01"
    assert records[0]["session_id"] == "S01"
    assert records[0]["trial_id"] == requested_trial.trial_id
    printed = [
        json.loads(line)
        for line in output.getvalue().splitlines()
        if line.startswith("{")
    ]
    assert len(printed) == 1
    assert [
        measurement["coordinate_space"]
        for measurement in printed[0]["measurements"]
    ] == ["image_2d", "image_3d", "world_3d"]
    assert camera.released
    assert detector.closed
