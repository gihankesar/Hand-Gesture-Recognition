"""Synthetic static hand geometry for software tests only."""

import numpy as np

from gesture.views import Landmarks


def hand(extended=4, side="Right"):
    points = [(0, -1), (-1.6, -0.5), (-1.4, -0.2), (-1, 0), (-0.4, 0.3)]
    for i, x in enumerate([-1, 0, 0.6, 1]):
        points.extend([(x, 0), (x, 0.6)])
        points.extend(
            [(x, 1), (x, 1.3)] if i < extended else [(x + 0.3, 0.6), (x + 0.3, 0.3)]
        )
    cartesian = np.column_stack([points, np.zeros(21)])
    return Landmarks(
        cartesian / (6, 4.5, 6) + (0.5, 0.5, 0), cartesian * 0.04, 640, 480, side
    )
