"""Version 1 of the camera-free, single-stream recognition API."""

import math
from numbers import Real

from .engine import Engine
from .streams import Streams
from .views import Landmarks, coordinates
from .vocabulary import registry

API_VERSION = "1.0"


def raw(image, world, width, height, side="Unknown"):
    if any(type(k) is not int or not 1 <= k <= 16384 for k in (width, height)):
        raise ValueError("Expected positive frame dimensions")
    if side not in ("Left", "Right", "Unknown"):
        raise ValueError("Unexpected handedness")
    result = []
    for points in (image, world):
        parsed = coordinates(points)
        if points is not None and parsed is None:
            raise ValueError("Each view must contain 21 finite xyz triples")
        result.append(parsed)
    return Landmarks(*result, width, height, side)


class Recognizer:
    def __init__(
        self,
        *,
        research=False,
        arbitrate=False,
        personal_path=None,
        trusted_model=None,
        **settings,
    ):
        if trusted_model and personal_path:
            raise ValueError("Select at most one optional model")
        if trusted_model:
            from .learning import load_model

            settings["model"] = load_model(trusted_model)
        self.engine = Engine(
            streams=Streams(arbitrate=arbitrate) if research or arbitrate else None,
            **settings,
        )
        if personal_path:
            from .personal import PersonalModel

            self.engine.set_personal(PersonalModel.load(personal_path))
        self.registry = registry(
            self.engine.personal.entries if self.engine.personal else ()
        )
        self.last = None

    def interrupt(self):
        self.engine.interrupt()

    def push(self, timestamp_ms, hands):
        try:
            if (
                not isinstance(timestamp_ms, Real)
                or not math.isfinite(timestamp_ms)
                or timestamp_ms < 0
                or (self.last is not None and timestamp_ms <= self.last)
            ):
                raise ValueError("Timestamps must strictly increase in milliseconds")
            if len(hands) > 2:
                raise ValueError("Expected up to two detections")
            batch = [
                raw(h.image, h.world, h.width, h.height, h.handedness)
                if isinstance(h, Landmarks)
                else raw(**h)
                for h in hands
            ]
            result = self.engine.update(batch, timestamp_ms)
            self.last = timestamp_ms
            return result
        except (TypeError, ValueError, OverflowError):
            self.interrupt()
            raise

    def stream(self, observations):
        for tick, hands in observations:
            yield self.push(tick, hands)
