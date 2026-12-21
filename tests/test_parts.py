import numpy as np
import pytest
import trimesh

from bench_qc.parts import check_mesh, scan_deviation, wall_thickness

SPEC = {"size": [40, 20, 10], "size_tol": 0.2, "volume": 8000, "volume_tol_pct": 2, "min_wall": 2, "bodies": 1}


def failed(mesh, **change):
    return {r["check"] for r in check_mesh(mesh, SPEC | change) if not r["pass"]}


def box():
    return trimesh.creation.box([40, 20, 10])


def test_good_part_passes():
    assert failed(box()) == set()


def test_each_fault_is_caught_by_the_right_check():
    shrunk = box(); shrunk.apply_scale(0.99)
    assert failed(shrunk) == {"size x", "volume error %"}
    holed = box(); holed.update_faces(np.arange(len(holed.faces)) != 0)
    assert "watertight" in failed(holed)
    extra = trimesh.util.concatenate([box(), trimesh.creation.box([1, 1, 1], transform=trimesh.transformations.translation_matrix([0, 0, 5.5 + 1]))])
    assert "separate bodies" in failed(extra)


def test_wall_thickness_of_a_hollow_box():
    outer, inner = trimesh.creation.box([40, 20, 10]), trimesh.creation.box([38, 18, 8])
    hollow = trimesh.boolean.difference([outer, inner], engine="manifold")
    assert np.median(wall_thickness(hollow)) == pytest.approx(1.0, abs=1e-3)
    assert "wall, 1st percentile" in failed(hollow, bodies=2)


def test_scan_is_lined_up_and_a_bump_is_measured():
    part = trimesh.creation.box([40, 20, 10]).subdivide().subdivide().subdivide()
    pts, faces = trimesh.sample.sample_surface(part, 3000, seed=1)
    bump = (np.abs(pts[:, 0] - 10) < 2) & (np.abs(pts[:, 1]) < 2) & (pts[:, 2] > 4.99)
    assert bump.sum() > 3
    pts = pts + part.face_normals[faces] * (0.5 * bump)[:, None]
    move = trimesh.transformations.euler_matrix(0.02, -0.03, 0.02); move[:3, 3] = [0.4, -0.3, 0.2]
    r = scan_deviation(trimesh.transform_points(pts, move), part, tol=0.1)
    assert r["deviation"][bump].mean() == pytest.approx(0.5, abs=0.05)
    assert np.abs(r["deviation"][~bump]).max() < 0.1
