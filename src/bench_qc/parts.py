"""Check a part's mesh before printing, and a scan of the part after."""

import numpy as np
import trimesh
from trimesh.registration import icp


def wall_thickness(mesh, samples=4000, seed=0) -> np.ndarray:
    """Distance from points on the surface straight through to the far side."""
    points, faces = trimesh.sample.sample_surface(mesh, samples, seed=seed)
    inward = -mesh.face_normals[faces]
    start = points + inward * mesh.scale * 1e-6
    hits, rays, _ = mesh.ray.intersects_location(start, inward, multiple_hits=False)
    return np.linalg.norm(hits - points[rays], axis=1)


def check_mesh(mesh, spec) -> list[dict]:
    """Compare a mesh with a specification. Dimensions in mm, volume in mm3.

    spec: size (3 nominal), size_tol, volume, volume_tol_pct, min_wall, bodies
    """
    rows = []

    def add(name, value, limit, ok):
        rows.append({"check": name, "value": value, "limit": limit, "pass": bool(ok)})

    add("watertight", mesh.is_watertight, "True", mesh.is_watertight)
    add("consistent winding", mesh.is_winding_consistent, "True", mesh.is_winding_consistent)
    bodies = len(mesh.split(only_watertight=False))
    add("separate bodies", bodies, str(spec["bodies"]), bodies == spec["bodies"])
    for axis, got, want in zip("xyz", mesh.extents, spec["size"]):
        add(f"size {axis}", round(float(got), 3), f"{want} +/- {spec['size_tol']}", abs(got - want) <= spec["size_tol"])
    if mesh.is_watertight:  # volume and thickness mean nothing on an open mesh
        off = 100 * (mesh.volume / spec["volume"] - 1)
        add("volume error %", round(float(off), 2), f"+/- {spec['volume_tol_pct']}", abs(off) <= spec["volume_tol_pct"])
        wall = float(np.percentile(wall_thickness(mesh), 1))
        add("wall, 1st percentile", round(wall, 3), f">= {spec['min_wall']}", wall >= spec["min_wall"])
    else:
        add("volume error %", None, "needs a closed mesh", False)
        add("wall, 1st percentile", None, "needs a closed mesh", False)
    return rows


def scan_deviation(scan_points, nominal, tol) -> dict:
    """Line a scan up with the nominal part and measure how far it is off.

    Positive deviation means extra material. ICP only finds the nearest fit, so
    the scan should start within a few degrees and millimetres of the part.
    """
    matrix, aligned, _ = icp(scan_points, nominal, max_iterations=100, threshold=1e-9,
                             scale=False, reflection=False)
    deviation = -trimesh.proximity.signed_distance(nominal, aligned)
    return {"matrix": matrix, "aligned": aligned, "deviation": deviation,
            "rms": float(np.sqrt(np.mean(deviation**2))), "max_abs": float(np.abs(deviation).max()),
            "within_tol_pct": float(100 * np.mean(np.abs(deviation) <= tol))}
