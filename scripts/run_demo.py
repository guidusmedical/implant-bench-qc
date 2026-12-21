"""Run every tool on made-up parts and measurements, and write results/.

The bracket, the limits and the measurements are invented for this demo.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import trimesh

from bench_qc.acceptance import k_two_sided, stack_up, tolerance_verdict, zero_failure_n
from bench_qc.alignment import tilt_noise_floor
from bench_qc.gauge import gauge_rr
from bench_qc.loadtest import analyse
from bench_qc.parts import check_mesh, scan_deviation

OUT = Path(__file__).resolve().parents[1] / "results"
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#777777"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})


def bracket(wall=5.0):
    """A plain L bracket with two bolt holes."""
    base = trimesh.creation.box(bounds=[[0, 0, 0], [50, 30, wall]])
    upright = trimesh.creation.box(bounds=[[0, 0, 0], [wall, 30, 40]])
    hole = trimesh.creation.cylinder(radius=3, height=30, sections=64)
    holes = [hole.copy().apply_translation([35, y, 0]) for y in (8, 22)]
    return trimesh.boolean.difference([trimesh.boolean.union([base, upright], engine="manifold"), *holes], engine="manifold")


def inspect_meshes():
    good = bracket()
    spec = {"size": [50, 30, 40], "size_tol": 0.2, "volume": good.volume, "volume_tol_pct": 1, "min_wall": 4.5, "bodies": 1}
    torn = good.copy(); torn.update_faces(np.arange(len(torn.faces)) != 5)
    shrunk = good.copy(); shrunk.apply_scale(0.99)
    parts = {"as designed": good, "missing triangle": torn, "printed 1% small": shrunk, "wall too thin": bracket(4.0)}
    rows = [{"part": n, **r} for n, m in parts.items() for r in check_mesh(m, spec)]
    return good, pd.DataFrame(rows)


def scan(good, rng):
    """A pretend scan: 0.05 mm noise and an upright that leans 0.6 mm at the top."""
    pts, _ = trimesh.sample.sample_surface(good, 6000, seed=4)
    pts = pts + rng.normal(0, 0.05, pts.shape)
    pts[:, 0] += np.where(pts[:, 0] < 5.2, 0.6 * (np.clip(pts[:, 2] - 5, 0, None) / 35) ** 2, 0)
    move = trimesh.transformations.euler_matrix(0.02, 0.01, -0.02); move[:3, 3] = [0.5, -0.4, 0.3]
    return scan_deviation(trimesh.transform_points(pts, move), good, tol=0.25)


def gauge_study(rng):
    part = rng.normal(0, 1.0, 10); operator = [0.0, 0.10, -0.15]
    return pd.DataFrame([{"part": p, "operator": o, "value": part[p] + operator[o] + rng.normal(0, 0.18)}
                         for p in range(10) for o in range(3) for _ in range(3)])


def load_curves(rng):
    x = np.linspace(0, 4, 800)
    curves = []
    for _ in range(12):
        k, y0, slack = rng.normal(900, 40), rng.normal(1150, 45), rng.uniform(0.05, 0.3)
        s = np.clip(x - slack, 0, None)
        curves.append((x, y0 * np.tanh(k * s / y0) + 40 * s + rng.normal(0, 3, len(x))))
    return curves


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(7)
    good, checks = inspect_meshes()
    checks.to_csv(OUT / "part_checks.csv", index=False)
    dev = scan(good, rng)
    gauge = gauge_rr(gauge_study(rng))
    curves = load_curves(rng)
    tests = pd.DataFrame([analyse(x, y, offset=0.2) for x, y in curves])
    tests.round(3).to_csv(OUT / "load_tests.csv", index=False)
    yield_ok = tolerance_verdict(tests["yield_load"], lower=800)
    stack = stack_up([12.0, 8.0, 3.0, 1.0], [0.10, 0.10, 0.05, 0.05])
    summary = {
        "scan rms, mm": dev["rms"], "scan within 0.25 mm, %": dev["within_tol_pct"], "scan worst, mm": dev["max_abs"],
        "gauge share of study variation, %": gauge["gauge_pct_of_study"], "distinct categories": gauge["distinct_categories"],
        "yield load mean, N": yield_ok["mean"], "yield load lower 95/95 bound, N": yield_ok["low"],
        "yield load meets 800 N": yield_ok["pass"], "tilt noise floor, 12 points, r 20 mm, 0.02 mm probe, deg": tilt_noise_floor(20, 12, 0.02),
        "stack worst case, mm": stack["worst_case"], "stack root sum square, mm": stack["rss"],
        "parts for 95/95 with zero failures": zero_failure_n(0.95, 0.95), "k for n=12, 95/95, two sided": k_two_sided(12, .95, .95)}
    pd.Series(summary, name="value").rename_axis("measure").map(lambda v: round(v, 4) if isinstance(v, float) else v).to_csv(OUT / "summary.csv")

    fig, ax = plt.subplots(1, 3, figsize=(13, 4.1), constrained_layout=True)
    p, d = dev["aligned"], dev["deviation"]
    side = np.argsort(np.abs(d))
    s = ax[0].scatter(p[side, 0], p[side, 2], c=d[side], s=5, cmap="RdBu_r", vmin=-0.6, vmax=0.6, rasterized=True)
    ax[0].set(title="Scan against design", xlabel="x, mm", ylabel="z, mm", aspect="equal")
    fig.colorbar(s, ax=ax[0], label="deviation, mm", shrink=0.8)
    for (x, y), (_, r) in zip(curves, tests.iterrows()):
        ax[1].plot(x, y, color=BLUE, alpha=0.35, lw=1)
        ax[1].plot(r.yield_displacement, r.yield_load, "o", color=ORANGE, ms=4)
    ax[1].plot([], [], "o", color=ORANGE, ms=4, label="yield, 0.2 mm offset")
    ax[1].legend(frameon=False, loc="lower right")
    ax[1].set(title="Load tests", xlabel="displacement, mm", ylabel="load, N", ylim=(0, None))
    ax[2].axvline(800, color=GREY, ls="--"); ax[2].text(800, 0.96, " requirement, 800 N", color=GREY, transform=ax[2].get_xaxis_transform(), va="top")
    ax[2].plot(tests["yield_load"], np.linspace(0.35, 0.65, len(tests)), "o", color=ORANGE)
    ax[2].text(tests["yield_load"].mean(), 0.72, "12 parts tested", color=ORANGE, ha="center")
    ax[2].axvline(yield_ok["low"], color=BLUE)
    ax[2].text(yield_ok["low"], 0.08, " 95% of parts are\n above this line,\n with 95% confidence", color=BLUE, transform=ax[2].get_xaxis_transform(), bbox={"fc": "white", "ec": "none", "pad": 1})
    ax[2].set(title="What 12 tests let you claim", xlabel="yield load, N", ylim=(0, 1), yticks=[])
    fig.savefig(OUT / "demo.png", dpi=150)
    print(checks[~checks["pass"]].to_string(index=False)); print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
