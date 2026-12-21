"""How many parts to test, and what the results let you claim."""

import math

import numpy as np
from scipy import stats


def zero_failure_n(reliability, confidence) -> int:
    """Parts to test, all passing, to claim this reliability at this confidence."""
    if not (0 < reliability < 1 and 0 < confidence < 1):
        raise ValueError("reliability and confidence must be between 0 and 1")
    return math.ceil(math.log(1 - confidence) / math.log(reliability) - 1e-12)


def reliability_shown(n, failures, confidence) -> float:
    """Lower bound on the true pass rate (Clopper-Pearson, one sided)."""
    if not 0 <= failures <= n or n < 1:
        raise ValueError("failures must be between 0 and n")
    return 0.0 if failures == n else float(stats.beta.ppf(1 - confidence, n - failures, failures + 1))


def k_one_sided(n, coverage, confidence) -> float:
    """Exact factor from the noncentral t distribution."""
    return float(stats.nct.ppf(confidence, n - 1, stats.norm.ppf(coverage) * math.sqrt(n)) / math.sqrt(n))


def k_two_sided(n, coverage, confidence) -> float:
    """Howe's approximation, as given in the NIST handbook."""
    z = stats.norm.ppf((1 + coverage) / 2)
    return float(z * math.sqrt((n - 1) * (1 + 1 / n) / stats.chi2.ppf(1 - confidence, n - 1)))


def tolerance_verdict(x, lower=None, upper=None, coverage=0.95, confidence=0.95) -> dict:
    """Do the limits hold for `coverage` of all parts, not just the tested ones?"""
    x = np.asarray(x, float)
    if lower is None and upper is None:
        raise ValueError("Give at least one limit")
    if len(x) < 3 or not np.isfinite(x).all():
        raise ValueError("Need at least three finite measurements")
    two = lower is not None and upper is not None
    k = (k_two_sided if two else k_one_sided)(len(x), coverage, confidence)
    mean, sd = x.mean(), x.std(ddof=1)
    low, high = mean - k * sd, mean + k * sd
    ok = (lower is None or low >= lower) and (upper is None or high <= upper)
    normal_p = float(stats.shapiro(x).pvalue) if sd > 0 else 1.0
    return {"n": len(x), "mean": float(mean), "sd": float(sd), "k": k,
            "low": float(low) if lower is not None else None, "high": float(high) if upper is not None else None,
            "normality_p": normal_p, "normal_enough": normal_p >= 0.05, "pass": bool(ok)}


def stack_up(nominal, tol, sensitivity=None, draws=200_000, seed=0) -> dict:
    """Variation of an assembly built from several toleranced dimensions.

    Tolerances are plus or minus limits, read as three standard deviations for
    the statistical results.
    """
    nominal, tol = np.asarray(nominal, float), np.asarray(tol, float)
    s = np.ones_like(nominal) if sensitivity is None else np.asarray(sensitivity, float)
    if not nominal.shape == tol.shape == s.shape or (tol < 0).any():
        raise ValueError("nominal, tol and sensitivity must match and tolerances cannot be negative")
    sim = np.random.default_rng(seed).normal(nominal, tol / 3, (draws, len(nominal))) @ s
    return {"nominal": float(nominal @ s), "worst_case": float(np.abs(s) @ tol),
            "rss": float(np.sqrt(((s * tol) ** 2).sum())),
            "simulated_99_73": float(np.diff(np.percentile(sim, [0.135, 99.865]))[0] / 2)}
