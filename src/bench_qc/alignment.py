"""Angle and gap between two seated parts, from points probed on their rims."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Plane:
    centre: np.ndarray
    normal: np.ndarray
    flatness: float  # peak to valley distance of the points from the plane


def fit_plane(points) -> Plane:
    """Least squares plane by singular value decomposition."""
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 3:
        raise ValueError("Need at least three 3D points")
    centre = p.mean(axis=0)
    _, s, vt = np.linalg.svd(p - centre, full_matrices=False)
    if s[1] < 1e-9 * max(s[0], 1e-30) or s[0] == 0:
        raise ValueError("Points lie on a line, so the plane is undefined")
    d = (p - centre) @ vt[2]
    return Plane(centre, vt[2], float(d.max() - d.min()))


def tilt_degrees(a: Plane, b: Plane) -> float:
    """Angle between two planes, 0 to 90. arctan2 stays accurate near zero,
    where arccos of a dot product loses about half its digits."""
    cross = np.linalg.norm(np.cross(a.normal, b.normal))
    return float(np.degrees(np.arctan2(cross, abs(a.normal @ b.normal))))


def seating(reference_rim, part_rim) -> dict:
    """How a part sits against its reference: tilt, and height of its rim above
    the reference plane. A positive range means one side sits higher."""
    ref, part = fit_plane(reference_rim), fit_plane(part_rim)
    n = ref.normal if (part.centre - ref.centre) @ ref.normal >= 0 else -ref.normal
    height = (np.asarray(part_rim, float) - ref.centre) @ n
    return {"tilt_deg": tilt_degrees(ref, part), "height_min": float(height.min()),
            "height_max": float(height.max()), "reference_flatness": ref.flatness}


def tilt_noise_floor(radius, n_points, probe_sd) -> float:
    """Average tilt (degrees) reported for two perfectly parallel rims.

    Tilt cannot be negative, so probe noise alone gives a positive reading. For
    n points evenly spaced on a circle, each slope of a fitted plane has standard
    deviation sd*sqrt(2/n)/r. The difference of two planes is sqrt(2) larger, and
    the length of the two slopes follows a Rayleigh distribution.
    """
    if n_points < 3:
        raise ValueError("Need at least three points")
    sd = np.sqrt(2) * probe_sd * np.sqrt(2 / n_points) / radius
    return float(np.degrees(sd * np.sqrt(np.pi / 2)))
