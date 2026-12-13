"""Small NumPy teaching examples for finite paired observations."""

import numpy as np


def pairs(x, y):
    if len(x) != len(y):
        raise ValueError("Pair counts differ")
    rows = []
    for a, b in zip(x, y):
        try:
            row = float(a), float(b)
        except (TypeError, ValueError, OverflowError):
            continue
        if np.isfinite(row).all():
            rows.append(row)
    return np.asarray(rows, float).reshape(-1, 2).T


def pearson(x, y):
    x, y = pairs(x, y)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    a, b = x - x.mean(), y - y.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def r_squared(actual, predicted):
    y, estimate = pairs(actual, predicted)
    if len(y) < 2 or np.ptp(y) == 0:
        return np.nan
    return float(1 - np.sum((y - estimate) ** 2) / np.sum((y - y.mean()) ** 2))


def regression(x, y, degree):
    """Coefficients in increasing powers, then in-sample R²."""
    if degree not in (1, 2):
        raise ValueError("Expected a linear or quadratic fit")
    x, y = pairs(x, y)
    if len(np.unique(x)) <= degree:
        return None
    design = np.vander(x, degree + 1, increasing=True)
    coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank < degree + 1:
        return None
    return coef, r_squared(y, design @ coef)


def gradient_descent(x, y, rate=0.1, steps=500):
    """Fit a straight line by batch descent on half the mean squared error."""
    if not 0 < rate < 2 or steps < 1:
        raise ValueError("Require 0 < rate < 2 and positive step count")
    x, y = pairs(x, y)
    if len(x) < 2 or np.ptp(x) == 0:
        return None
    center, scale = x.mean(), x.std()
    design = np.column_stack((np.ones(len(x)), (x - center) / scale))
    weights = np.zeros(2)
    for _ in range(steps):
        residual = design @ weights - y
        weights -= rate * (design.T @ residual) / len(x)
    slope = weights[1] / scale
    return np.array([weights[0] - slope * center, slope])


def improvement(baseline, local):
    base_values, local_values = pairs([baseline], [local])
    if not len(base_values) or base_values[0] <= 0 or local_values[0] < 0:
        return np.nan
    return float(100 * (1 - local_values[0] / base_values[0]))


def coverage(rows):
    """Share of ALL attempts with valid geometry inside the target."""
    return (
        100
        * sum(r.get("valid") == "1" and r.get("target_ok") == "1" for r in rows)
        / len(rows)
        if rows
        else np.nan
    )
