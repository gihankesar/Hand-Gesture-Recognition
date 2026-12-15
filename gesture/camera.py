"""Shared experimental CPU capture and inference, without a GUI dependency."""

from dataclasses import dataclass
from contextlib import contextmanager
import os
import tempfile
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
    camera_ms: float = 0


def frames(index, *, video=False):
    if video:
        yield from _read(index, video)
    else:
        with camera_lease():
            yield from _read(index, False)


@contextmanager
def camera_lease():
    """Coordinate Communicator, Studio and collectors across local processes."""
    path = Path(tempfile.gettempdir()) / "gesture-communicator.camera.lock"
    with path.open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(
                "Camera in use. Stop the camera in the other workspace first."
            ) from exc
        yield


def _read(index, video):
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
        if not camera.isOpened() and video:
            raise RuntimeError(f"Cannot open recording {index}")
        if not camera.isOpened():
            raise RuntimeError(
                f"Cannot open camera {index}. Check permissions or choose another camera."
            )
        count = 0
        if video:
            fps = camera.get(cv2.CAP_PROP_FPS)
            if not 0 < fps <= 1000:
                raise ValueError("Invalid recording frame rate")
        else:
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        previous = -1
        with vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                capture_start = perf_counter_ns()
                ok, image = camera.read()
                capture_ms = (perf_counter_ns() - capture_start) / 1e6
                if not ok and video and count:
                    return
                if not ok:
                    raise RuntimeError("Camera disconnected or frame unavailable")
                now = (
                    round(count * 1000 / fps) if video else monotonic_ns() // 1_000_000
                )
                count += 1
                previous = max(now, previous + 1)
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                start = perf_counter_ns()
                result = detector.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), previous
                )
                ms = (perf_counter_ns() - start) / 1e6
                height, width = rgb.shape[:2]
                yield Frame(
                    rgb, from_result(result, width, height), now, ms, capture_ms
                )
    finally:
        camera.release()
