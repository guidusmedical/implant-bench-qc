import numpy as np
import pytest

from bench_qc.loadtest import analyse


def curve(k=500.0, yield_at=2.0, hardening=50.0, slack=0.3, noise=0.0):
    """Slack, then a straight line of slope k, then a shallower line."""
    x = np.linspace(0, 6, 1201)
    s = np.clip(x - slack, 0, None)
    y = np.where(s < yield_at, k * s, k * yield_at + hardening * (s - yield_at))
    return x, y + np.random.default_rng(0).normal(0, noise, len(x)) * (noise > 0)


def test_known_curve():
    r = analyse(*curve(), offset=0.2)
    assert r["stiffness"] == pytest.approx(500)
    assert r["slack"] == pytest.approx(0.3)
    # Lines cross where 500(s - 0.2) = 1000 + 50(s - 2), so s = 1000/450
    assert r["yield_displacement"] == pytest.approx(0.3 + 1000 / 450, abs=1e-6)
    assert r["yield_load"] == pytest.approx(500 * (1000 / 450 - 0.2), abs=1e-3)


def test_noise_moves_the_answer_only_slightly():
    r = analyse(*curve(noise=3), offset=0.2)
    assert r["stiffness"] == pytest.approx(500, rel=0.02)
    assert r["yield_load"] == pytest.approx(500 * (1000 / 450 - 0.2), rel=0.02)


def test_a_part_that_never_yields_says_so():
    x = np.linspace(0, 2, 200)
    assert analyse(x, 300 * x, offset=0.2)["yield_load"] is None


def test_bad_curves_are_rejected():
    x, y = curve()
    with pytest.raises(ValueError, match="increase"):
        analyse(x[::-1], y, 0.2)
