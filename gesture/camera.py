"""Shared experimental CPU capture and inference, without a GUI dependency."""

from dataclasses import dataclass
from pathlib import Path
from time import monotonic_ns, perf_counter_ns

import cv2
import numpy as np

from .views import Landmarks, from_result


@dataclass
class Frame:
    rgb: np.ndarray
    hands: list[Landmarks]
    time_ms: int
    detection_ms: float


def frames(index):
    import mediapipe as mp

    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(
                Path(__file__).resolve().parents[1] / "hand_landmarker.task"
            )
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    camera = cv2.VideoCapture(index)
    try:
        if not camera.isOpened():
            raise RuntimeError(
                f"Cannot open camera {index}. Check permissions or choose another camera."
            )
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        previous = -1
        with vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                ok, image = camera.read()
                if not ok:
                    raise RuntimeError("Camera disconnected or frame unavailable")
                now = monotonic_ns() // 1_000_000
                previous = max(now, previous + 1)
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                start = perf_counter_ns()
                result = detector.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), previous
                )
                ms = (perf_counter_ns() - start) / 1e6
                height, width = rgb.shape[:2]
                yield Frame(rgb, from_result(result, width, height), now, ms)
    finally:
        camera.release()
