import numpy as np
import pandas as pd
import pytest
from scipy import stats

from bench_qc.acceptance import (k_one_sided, k_two_sided, reliability_shown, stack_up,
                                 tolerance_verdict, zero_failure_n)
from bench_qc.gauge import gauge_rr

# Standard teaching data set for gauge studies: 10 parts, 3 operators, 3 trials.
STUDY = {
    "A": [[.29, -.56, 1.34, .47, -.80, .02, .59, -.31, 2.26, -1.36], [.41, -.68, 1.17, .50, -.92, -.11, .75, -.20, 1.99, -1.25], [.64, -.58, 1.27, .64, -.84, -.21, .66, -.17, 2.01, -1.31]],
    "B": [[.08, -.47, 1.19, .01, -.56, -.20, .47, -.63, 1.80, -1.68], [.25, -1.22, .94, 1.03, -1.20, .22, .55, .08, 2.12, -1.62], [.07, -.68, 1.34, .20, -1.28, .06, .83, -.34, 2.19, -1.50]],
    "C": [[.04, -1.38, .88, .14, -1.46, -.29, .02, -.46, 1.77, -1.49], [-.11, -1.13, 1.09, .20, -1.07, -.67, .01, -.56, 1.45, -1.77], [-.15, -.96, .67, .11, -1.45, -.49, .21, -.49, 1.87, -2.16]],
}


def study():
    return pd.DataFrame([{"operator": o, "part": i, "value": v} for o, t in STUDY.items() for row in t for i, v in enumerate(row)])


def test_gauge_study_matches_minitab():
    # https://support.minitab.com/minitab/help-and-how-to/quality-and-process-improvement/measurement-system-analysis/how-to/gage-study/crossed-gage-r-r-study/before-you-start/example
    g = gauge_rr(study())
    assert g["p_interaction"] == pytest.approx(0.974, abs=5e-4)
    assert g["sd_repeatability"] == pytest.approx(0.19993, abs=1e-5)
    assert g["sd_reproducibility"] == pytest.approx(0.22684, abs=1e-5)
    assert g["sd_gauge"] == pytest.approx(0.30237, abs=1e-5)
    assert g["sd_part"] == pytest.approx(1.04233, abs=1e-5)
    assert g["gauge_pct_of_study"] == pytest.approx(27.86, abs=0.005)
    assert g["distinct_categories"] == 4


def test_unbalanced_gauge_study_is_rejected():
    with pytest.raises(ValueError, match="balanced"):
        gauge_rr(study().iloc[1:])


def test_tolerance_factors_match_nist():
    # https://itl.nist.gov/div898/handbook/prc/section2/prc263.htm
    assert k_one_sided(43, 0.90, 0.99) == pytest.approx(1.8740, abs=5e-5)
    assert k_one_sided(6, 0.90, 0.99) == pytest.approx(4.4111, abs=5e-5)
    assert k_two_sided(43, 0.90, 0.99) == pytest.approx(2.217, abs=1e-3)


def test_zero_failure_sample_sizes():
    assert [zero_failure_n(r, c) for r, c in [(0.95, 0.95), (0.90, 0.95), (0.90, 0.90)]] == [59, 29, 22]
    assert reliability_shown(59, 0, 0.95) >= 0.95 > reliability_shown(58, 0, 0.95)


def test_tolerance_claim_holds_as_often_as_promised():
    rng, inside = np.random.default_rng(3), 0
    for _ in range(3000):
        v = tolerance_verdict(rng.normal(size=10), lower=-99, upper=99)
        inside += stats.norm.cdf(v["high"]) - stats.norm.cdf(v["low"]) >= 0.95
    assert inside / 3000 == pytest.approx(0.95, abs=0.015)


def test_every_part_in_limits_can_still_fail():
    x = [9.2, 9.6, 10.0, 10.4, 10.8]
    v = tolerance_verdict(x, lower=9, upper=11)
    assert min(x) >= 9 and max(x) <= 11 and not v["pass"]


def test_stack_up():
    s = stack_up([10, 5, 2], [0.3, 0.4, 0.0], sensitivity=[1, -1, 1])
    assert (s["nominal"], s["worst_case"], s["rss"]) == pytest.approx((7, 0.7, 0.5))
    assert s["simulated_99_73"] == pytest.approx(0.5, rel=0.03)
