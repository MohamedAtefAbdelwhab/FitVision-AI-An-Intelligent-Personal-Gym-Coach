import numpy as np


def angle_at(a, b, c):
    u = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    v = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
    scale = np.linalg.norm(u) * np.linalg.norm(v)
    if scale < 1e-8:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / scale, -1.0, 1.0))))


def clamp01(value):
    return float(min(max(value, 0.0), 1.0))


def ramp(value, low, high):
    """0 at low, 1 at high, straight line between. Works when high is smaller than low."""
    if value is None or not np.isfinite(value):
        return float("nan")
    if high == low:
        return 1.0 if value >= high else 0.0
    return clamp01((value - low) / (high - low))


def clean(values):
    arr = np.asarray(list(values), dtype=float)
    return arr[np.isfinite(arr)]


def percentile(values, q, default=float("nan")):
    arr = clean(values)
    if arr.size == 0:
        return default
    return float(np.percentile(arr, q))


def median(values, default=float("nan")):
    arr = clean(values)
    if arr.size == 0:
        return default
    return float(np.median(arr))


def spread(values):
    arr = clean(values)
    if arr.size == 0:
        return float("nan")
    return float(arr.max() - arr.min())


def std(values):
    arr = clean(values)
    if arr.size < 2:
        return float("nan")
    return float(arr.std())
