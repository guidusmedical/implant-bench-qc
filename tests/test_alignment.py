import numpy as np
import pytest

from bench_qc.alignment import fit_plane, seating, tilt_degrees, tilt_noise_floor


def rim(radius=20.0, n=12, tilt=0.0, height=0.0, noise=0.0, rng=None):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    p = np.c_[radius * np.cos(a), radius * np.sin(a), np.zeros(n)]
    t = np.radians(tilt)
    p = p @ np.array([[1, 0, 0], [0, np.cos(t), np.sin(t)], [0, -np.sin(t), np.cos(t)]])
    p[:, 2] += height
    return p + (rng.normal(0, noise, p.shape) if noise else 0)


@pytest.mark.parametrize("angle", [0.0, 1e-5, 0.5, 3.0, 45.0])
def test_known_tilt_is_recovered(angle):
    assert tilt_degrees(fit_plane(rim()), fit_plane(rim(tilt=angle))) == pytest.approx(angle, abs=1e-9)


def test_answer_does_not_depend_on_where_the_part_sits():
    q, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))
    a, b = seating(rim(), rim(tilt=2, height=1)), seating(rim() @ q + 100, rim(tilt=2, height=1) @ q + 100)
    assert a == pytest.approx(b, abs=1e-9)
    assert a["height_max"] - a["height_min"] == pytest.approx(2 * 20 * np.sin(np.radians(2)))


def test_noise_floor_matches_simulation():
    rng = np.random.default_rng(2)
    seen = [tilt_degrees(fit_plane(rim(noise=0.02, rng=rng)), fit_plane(rim(noise=0.02, rng=rng))) for _ in range(4000)]
    assert np.mean(seen) == pytest.approx(tilt_noise_floor(20, 12, 0.02), rel=0.03)


def test_points_on_a_line_are_rejected():
    with pytest.raises(ValueError, match="line"):
        fit_plane([[0, 0, 0], [1, 1, 1], [2, 2, 2]])
