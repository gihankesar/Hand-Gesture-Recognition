"""Experimental hand-local coordinates for 21 three-dimensional landmarks."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class LocalGeometry:
    coordinates: np.ndarray
    basis: np.ndarray
    origin: np.ndarray
    scale: float
    palm_orientation: float


def extract_local(points) -> LocalGeometry | None:
    """Return wrist-centered, palm-width-scaled coordinates, or None.

    Basis columns are across-palm, along-palm and their cross product.
    Input must use consistent Cartesian units. No handedness mirroring.
    """
    try:
        p = np.asarray(points, dtype=float)
    except (ValueError, TypeError, OverflowError):
        return None
    if p.shape != (21, 3) or not np.isfinite(p).all():
        return None
    u = p[17] - p[5]
    v = p[9] - p[0]
    scale = float(np.linalg.norm(u))
    length = float(np.linalg.norm(v))
    if not np.isfinite([scale, length]).all():
        return None
    if min(scale, length) <= 1e-9 or scale < 0.15 * length:
        return None
    x = u / scale
    perpendicular = v - np.dot(v, x) * x
    norm = np.linalg.norm(perpendicular)
    if norm < 0.15 * length:
        return None
    y = perpendicular / norm
    z = np.cross(x, y)
    z /= np.linalg.norm(z)
    basis = np.column_stack((x, y, z))
    coordinates = ((p - p[0]) / scale) @ basis
    if not np.isfinite(coordinates).all():
        return None
    orientation = float(np.degrees(np.arccos(np.clip(abs(z[2]), 0, 1))))
    origin = p[0].copy()
    for array in (coordinates, basis, origin):
        array.setflags(write=False)
    return LocalGeometry(coordinates, basis, origin, scale, orientation)
