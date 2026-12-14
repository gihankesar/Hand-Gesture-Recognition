"""Paired, independent geometry views for the experimental recognizer."""

from dataclasses import dataclass

import numpy as np

from .adaptive import FEATURES
from .geometry import Features, extract
from .local_geometry import LocalGeometry, extract_local

MODES = ("image3d", "world3d")
SWITCH_DEG = 45.0


@dataclass(frozen=True)
class View:
    features: Features | None
    local: LocalGeometry | None
    status: str

    @property
    def valid(self):
        return self.features is not None

    def vector(self, kind):
        """The legacy CSV only supports thumb and geometric features."""
        f = self.features
        if f is None:
            return None
        if kind == "thumb":
            return np.array([getattr(f, name) for name in FEATURES])
        angles = np.array(
            [
                *f.pip,
                *f.dip,
                f.index_base,
                f.thumb_ip,
                f.thumb_direction,
                f.thumb_reference_angle,
                f.thumb_index_gap,
                f.thumb_palm_gap,
                f.spread,
            ]
        )
        if kind == "geometry":
            return angles
        if self.local is None:
            return None
        local = self.local.coordinates.ravel()
        if kind == "local":
            return local
        if kind == "hybrid":
            return np.concatenate((angles, local))
        raise ValueError(f"Unknown feature family {kind}")


def coordinates(points):
    """Return a finite 21 × 3 array or a missing view."""
    try:
        array = np.asarray(points, dtype=float)
    except (ValueError, TypeError, OverflowError):
        return None
    if (
        array.shape != (21, 3)
        or not np.isfinite(array).all()
        or np.any(abs(array) > 1e6)
    ):
        return None
    return array


def measure(points):
    if points is None:
        return View(None, None, "missing or malformed landmarks")
    local = extract_local(points)
    if local is None:
        return View(None, None, "unstable palm basis")
    features = extract(points)
    if features is None or features.palm_orientation is None:
        return View(None, None, "invalid bones or palm normal")
    return View(features, local, "ok")


def preferred(tilt, switch_deg=SWITCH_DEG):
    """Experimental switch using the Image3D local basis, in degrees."""
    return "world3d" if tilt >= switch_deg else "image3d"


@dataclass(frozen=True)
class Views:
    image3d: View
    world3d: View
    handedness: str = "Unknown"

    def select(self, mode, switch_deg=SWITCH_DEG):
        """Choose a usable rule view. Learned features never swap units."""
        if mode == "auto":
            local = self.image3d.local
            mode = preferred(local.palm_orientation, switch_deg) if local else "world3d"
        if mode not in MODES:
            raise ValueError(f"Unsupported selection {mode}")
        other = "world3d" if mode == "image3d" else "image3d"
        for name in (mode, other):
            if getattr(self, name).valid:
                return name
        return None

    def vector(self, mode, kind):
        if mode in MODES:
            return getattr(self, mode).vector(kind)
        if mode == "paired":
            parts = [self.vector(name, kind) for name in MODES]
            if all(part is not None for part in parts):
                return np.concatenate(parts)
            return None
        raise ValueError(f"Unsupported model geometry {mode}")


@dataclass(frozen=True)
class Landmarks:
    """Raw MediaPipe outputs. Image xyz are normalized. World xyz are metres."""

    image: np.ndarray | None
    world: np.ndarray | None
    width: int
    height: int
    handedness: str

    def views(self, image_first_only=False):
        image = coordinates(self.image)
        if image is not None:
            image = image * (self.width, self.height, self.width)
        image_view = measure(image)
        if image_first_only and image_view.valid:
            world_view = View(None, None, "unused")
        else:
            world_view = measure(coordinates(self.world))
        return Views(image_view, world_view, self.handedness)


def from_result(result, width, height):
    """Keep detection indices aligned even when one result list is short."""

    def read(hand):
        try:
            return coordinates([(p.x, p.y, p.z) for p in hand])
        except (AttributeError, TypeError):
            return None

    worlds = getattr(result, "hand_world_landmarks", None) or []
    sides = getattr(result, "handedness", None) or []
    hands = []
    for i, image in enumerate(result.hand_landmarks):
        side = sides[i][0].category_name if i < len(sides) and sides[i] else None
        hands.append(
            Landmarks(
                read(image),
                read(worlds[i]) if i < len(worlds) else None,
                width,
                height,
                side if side in ("Left", "Right") else "Unknown",
            )
        )
    return hands
