"""Stiffness, yield and peak load from a load and displacement curve."""

import numpy as np


def analyse(displacement, load, offset, window=(0.1, 0.4)) -> dict:
    """Offset yield method.

    Stiffness is the steepest straight section between window[0] and window[1] of
    peak load, so slack at the start of the test does not lower it. Yield is
    where the curve meets a line of that slope shifted right by `offset`.
    """
    x, y = np.asarray(displacement, float), np.asarray(load, float)
    if x.shape != y.shape or len(x) < 20:
        raise ValueError("Need matching curves with at least 20 points")
    if (np.diff(x) <= 0).any():
        raise ValueError("Displacement must increase")
    peak = int(y.argmax())
    rising = np.arange(peak + 1)
    use = rising[(y[rising] >= window[0] * y[peak]) & (y[rising] <= window[1] * y[peak])]
    if len(use) < 8:
        raise ValueError("Too few points in the straight section")
    size = max(6, len(use) // 2)
    fits = [np.polyfit(x[use[i:i + size]], y[use[i:i + size]], 1) for i in range(len(use) - size + 1)]
    slope, intercept = max(fits, key=lambda f: f[0])
    toe = -intercept / slope
    gap = y - slope * (x - toe - offset)
    below = np.flatnonzero((gap[1:] <= 0) & (gap[:-1] > 0) & (x[1:] > toe + offset))
    result = {"stiffness": float(slope), "slack": float(toe), "peak_load": float(y[peak]),
              "energy_to_peak": float(np.trapezoid(y[:peak + 1], x[:peak + 1])),
              "yield_load": None, "yield_displacement": None}
    if len(below):
        i = below[0]
        t = gap[i] / (gap[i] - gap[i + 1])
        result["yield_displacement"] = float(x[i] + t * (x[i + 1] - x[i]))
        result["yield_load"] = float(y[i] + t * (y[i + 1] - y[i]))
    return result
