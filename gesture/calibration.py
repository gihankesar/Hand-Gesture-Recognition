"""Serializable numeric parameters. Profiles cannot specify executable model paths."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

from .preferences import atomic_text
from .rules import Thresholds
from .views import MODES


@dataclass(frozen=True)
class Calibration:
    mode: str = "image3d"
    hold_ms: int = 450
    release_ms: int = 350
    max_gap_ms: int = 250
    switch_deg: float = 45
    limits: Thresholds = Thresholds()

    def __post_init__(self):
        if self.mode not in (*MODES, "auto") or not 0 <= self.switch_deg <= 90:
            raise ValueError("Invalid geometry or tilt switch")
        if any(
            type(t) is not int or not 1 <= t <= 10000
            for t in (self.hold_ms, self.release_ms, self.max_gap_ms)
        ):
            raise ValueError("Durations must be 1–10000 ms")
        if not isinstance(self.limits, Thresholds) or not all(
            math.isfinite(n) for n in asdict(self.limits).values()
        ):
            raise ValueError("Invalid thresholds")

    @classmethod
    def current(cls, engine):
        gate = engine.gate
        return cls(
            engine.mode,
            gate.hold_ms,
            gate.release_ms,
            gate.max_gap_ms,
            engine.switch_deg,
            engine.limits,
        )

    def apply(self, engine):
        engine.mode = self.mode
        engine.limits = self.limits
        engine.switch_deg = self.switch_deg
        engine.gate.hold_ms = self.hold_ms
        engine.gate.release_ms = self.release_ms
        engine.gate.max_gap_ms = self.max_gap_ms
        engine.interrupt()

    def save(self, path):
        atomic_text(path, json.dumps(dict(version=1, **asdict(self)), indent=2))

    @classmethod
    def read(cls, path):
        values = json.loads(Path(path).read_text(encoding="utf8"))
        if not isinstance(values, dict) or values.pop("version", None) != 1:
            raise ValueError("Unsupported profile version")
        return cls(limits=Thresholds(**values.pop("limits")), **values)
