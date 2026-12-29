"""99% landing ellipse from a campaign

    uv run python -m stardust_sim.ellipse [CASE=FOLDER ...]
"""
import pathlib
import sys

import numpy as np
import polars as pl

from .check import (
    east_north_km,
    TARGET_LAT_DEG, TARGET_LON_DEG,
    REAL_LAT_DEG, REAL_LON_DEG,
)
from .dispersions import SCALARS, standardized
from .scenario import OPS_PRE_ENTRY_LAT_LON, OPS_REVISED_LAT_LON

ROOT = pathlib.Path(__file__).parent.parent
OUT = ROOT / "mc" / "out"
SPK_TRACK = ROOT / "data" / "spk_track.csv"

PROBABILITY = 0.99
K99 = float(np.sqrt(-2.0 * np.log(1.0 - PROBABILITY)))  # 3.035: the 2-D 99% scale factor

# same limits as mc/hooks/score.py
PEAK_G_MAX = 40.0
DROGUE_MACH = (1.2, 1.6)

BOOTSTRAP_N = 2000  # resamples for the axis-length intervals
TRACK_SPAN_KM = 50.0

# ops forecasts (ops paper p. 9, Fig. 10)
OPS = {
    "pre_entry": {"lat_lon": OPS_PRE_ENTRY_LAT_LON, "axes_km": (45.1, 19.2)},
    "revised": {"lat_lon": OPS_REVISED_LAT_LON, "axes_km": (38.1, 8.2)},
}
OPS_AREA_REDUCTION = 0.64

DEFAULT_CAMPAIGNS = {"pre_entry": "pre_entry_10k", "revised": "revised_10k"}  # paired: same seeds


def load(name: str) -> tuple[pl.DataFrame, int]:
    """results.csv joined with plan.csv"""
    folder = OUT / name
    plan = pl.read_csv(folder / "plan.csv")
    # older campaigns have no attitude z: they flew nominal (0)
    plan = plan.with_columns([pl.lit(0.0).alias(f"param.z_{s}") for s in SCALARS if f"param.z_{s}" not in plan.columns])
    z_cols = {f"param.z_{s}": f"z_{s}" for s in SCALARS}
    plan = plan.select(["run_id", *z_cols]).rename(z_cols)
    results = pl.read_csv(folder / "results.csv", infer_schema_length=None)
    return results.join(plan, on="run_id", how="left"), plan.height


def counts(df: pl.DataFrame, n_planned: int) -> dict:
    """every planned run in one bucket"""
    finished = df.filter(pl.col("status") == "ok")
    landed = finished.filter(pl.col("landed").fill_null(False))
    g_bad = landed["peak_g"] >= PEAK_G_MAX
    mach_bad = ~landed["drogue_mach"].is_between(*DROGUE_MACH)
    att_bad = pl.Series([False] * landed.height)  # older campaigns: not graded
    if "pass_drogue" in landed.columns:
        att_bad = ~(landed["pass_entry"] & landed["pass_heating"] & landed["pass_drogue"]).fill_null(False)
    return {
        "planned": n_planned,
        "crashed": n_planned - finished.height,  # includes runs missing from results
        "never landed": finished.height - landed.height,
        "g too high": int(g_bad.sum()),
        "drogue mach out": int(mach_bad.sum()),
        "attitude out": int(att_bad.sum()),
        "passed": int((~g_bad & ~mach_bad & ~att_bad).sum()),
        "landed": landed.height,
    }


def landed_runs(name: str) -> pl.DataFrame:
    """run_id and landing of every run that finished and landed"""
    df = pl.read_csv(OUT / name / "results.csv", infer_schema_length=None)
    return df.filter((pl.col("status") == "ok") & pl.col("landed").fill_null(False)).select(["run_id", "e_km", "n_km"])


def paired_landings(a: str, b: str) -> tuple[np.ndarray, np.ndarray]:
    """two campaigns on the same seeds, row k is the same run in both"""
    j = landed_runs(a).join(landed_runs(b), on="run_id", suffix="_b")
    return j.select(["e_km", "n_km"]).to_numpy(), j.select(["e_km_b", "n_km_b"]).to_numpy()


def mean_ci(x: np.ndarray, z: float = 1.96) -> tuple[float, float, float]:
    """mean and its 95% interval"""
    m = float(np.mean(x))
    half = z * float(np.std(x, ddof=1)) / np.sqrt(len(x))
    return m, m - half, m + half


def fit_ellipse(xy: np.ndarray, k: float = K99) -> dict:
    """center, covariance, k-sigma ellipse"""
    mu = xy.mean(axis=0)
    cov = np.cov(xy, rowvar=False)  # divides by N - 1
    lam, vec = np.linalg.eigh(cov)  # ascending: lam[1] is the long direction
    major = vec[:, 1]
    return {
        "mu": mu,
        "cov": cov,
        "major_km": 2 * k * np.sqrt(lam[1]),
        "minor_km": 2 * k * np.sqrt(lam[0]),
        "major_bearing_deg": float(np.degrees(np.arctan2(major[0], major[1])) % 180),  # from north, clockwise
        "area_km2": float(np.pi * k**2 * np.sqrt(lam[0] * lam[1])),
        "k": k,
    }


def mahalanobis(xy: np.ndarray, fit: dict) -> np.ndarray:
    """distance in standard deviations"""
    diff = np.atleast_2d(xy) - fit["mu"]
    return np.sqrt(np.einsum("ij,jk,ik->i", diff, np.linalg.inv(fit["cov"]), diff))


def ellipse_outline(fit: dict, n: int = 200) -> np.ndarray:
    """points on the ellipse for plotting"""
    a = np.linspace(0, 2 * np.pi, n)
    circle = np.stack([np.cos(a), np.sin(a)])
    return (fit["mu"][:, None] + fit["k"] * np.linalg.cholesky(fit["cov"]) @ circle).T


def coverage(xy: np.ndarray, fit: dict) -> tuple[float, float]:
    """share inside the 99% ellipse and the k that would hold 99%"""
    d = mahalanobis(xy, fit)
    return float(np.mean(d <= fit["k"])), float(np.quantile(d, PROBABILITY))


def bootstrap(xy: np.ndarray, rng: np.random.Generator, n: int = BOOTSTRAP_N) -> dict:
    """95% intervals on axes and area"""
    picks = rng.integers(0, len(xy), size=(n, len(xy)))
    fits = [fit_ellipse(xy[p]) for p in picks]
    return {key: tuple(np.percentile([f[key] for f in fits], [2.5, 97.5]))
            for key in ("major_km", "minor_km", "area_km2")}


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """wilson interval on a pass rate"""
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return float(center - half), float(center + half)


def track_bearing_deg() -> float:
    """ground track direction from the SPK track"""
    track = np.loadtxt(SPK_TRACK, delimiter=",", skiprows=1)
    lat, lon = track[:, 1], track[:, 2]
    en = np.array([east_north_km(a, b, lat[-1], lon[-1]) for a, b in zip(lat, lon)])
    k = np.flatnonzero(np.hypot(en[:, 0], en[:, 1]) >= TRACK_SPAN_KM)[-1]  # last point 50 km back
    e, n = -en[k]  # from that point to the end
    return float(np.degrees(np.arctan2(e, n)) % 360)


def to_track(xy: np.ndarray, bearing_deg: float) -> np.ndarray:
    """east/north -> downrange/crossrange"""
    b = np.radians(bearing_deg)
    down = np.array([np.sin(b), np.cos(b)])
    right = np.array([np.cos(b), -np.sin(b)])
    return np.stack([xy @ down, xy @ right], axis=-1)


def standardize(z: np.ndarray) -> np.ndarray:
    """plan z values -> sigmas"""
    to_std = np.vectorize(standardized)
    return np.column_stack([to_std(name, z[:, j]) for j, name in enumerate(SCALARS)])


def sensitivity(x: np.ndarray, y: np.ndarray) -> dict:
    """regression of landing on inputs, share of variance"""
    design = np.column_stack([np.ones(len(y)), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ beta
    var_y = np.var(y, ddof=1)
    return {
        "beta_km": beta[1:],
        "share": beta[1:] ** 2 * np.var(x, axis=0, ddof=1) / var_y,
        "residual_share": float(np.var(residual, ddof=1) / var_y),
        "r2": float(1 - np.var(residual, ddof=1) / var_y),
    }


def analyze(name: str, rng: np.random.Generator, bearing: float) -> dict | None:
    """report for one campaign"""
    folder = OUT / name
    if not (folder / "results.csv").exists():
        print(f"\n{name}: no results, skipped")
        return None
    df, n_planned = load(name)
    tally = counts(df, n_planned)
    landed = df.filter((pl.col("status") == "ok") & pl.col("landed").fill_null(False))
    xy = landed.select(["e_km", "n_km"]).to_numpy()
    z = landed.select([f"z_{s}" for s in SCALARS]).to_numpy()

    print(f"\n{name}")
    print("  " + ", ".join(f"{label} {value}" for label, value in tally.items()))
    if len(xy) < 3:
        print("  too few landings")
        return None

    fit = fit_ellipse(xy)
    inside, k_emp = coverage(xy, fit)
    boot = bootstrap(xy, rng)
    tr = fit_ellipse(to_track(xy, bearing))  # same cloud in downrange/crossrange
    cov_t = tr["cov"]
    mu_e, mu_n = fit["mu"]
    miss = float(np.hypot(mu_e, mu_n))
    real = east_north_km(REAL_LAT_DEG, REAL_LON_DEG, TARGET_LAT_DEG, TARGET_LON_DEG)
    d_real = float(mahalanobis(np.array(real), fit)[0])

    _, e_lo, e_hi = mean_ci(xy[:, 0])
    _, n_lo, n_hi = mean_ci(xy[:, 1])
    print(f"  center {mu_e:+.2f} E ({e_lo:+.2f} to {e_hi:+.2f}) {mu_n:+.2f} N ({n_lo:+.2f} to {n_hi:+.2f}), "
          f"{miss:.2f} km at {np.degrees(np.arctan2(mu_e, mu_n)) % 360:.0f} deg")
    print(f"  99% ellipse {fit['major_km']:.1f} x {fit['minor_km']:.1f} km, {fit['area_km2']:.0f} km^2 "
          f"(bootstrap {boot['major_km'][0]:.1f}-{boot['major_km'][1]:.1f} x "
          f"{boot['minor_km'][0]:.1f}-{boot['minor_km'][1]:.1f})")
    print(f"  long axis {fit['major_bearing_deg']:.0f} deg, "
          f"{_angle_between(fit['major_bearing_deg'], bearing):.0f} off the track")
    print(f"  downrange {2 * K99 * np.sqrt(cov_t[0, 0]):.1f} km, crossrange {2 * K99 * np.sqrt(cov_t[1, 1]):.1f} km")
    hits = int(np.sum(mahalanobis(xy, fit) <= fit["k"]))
    c_lo, c_hi = wilson(hits, len(xy))
    print(f"  {inside:.1%} inside ({c_lo:.1%}-{c_hi:.1%}), k for 99% {k_emp:.3f} (gaussian {K99:.3f})")
    print(f"  real landing d {d_real:.2f} -> {'inside' if d_real <= K99 else 'OUTSIDE'}")

    n = tally["landed"]
    passed = tally["passed"]
    lo, hi = wilson(passed, n)
    print(f"  passed {passed}/{n} = {passed / n:.1%} ({lo:.1%}-{hi:.1%})")
    causes = landed["main_cause"].value_counts().sort("main_cause")
    print("  main by " + ", ".join(f"{c} {k}" for c, k in causes.iter_rows()))

    dc = to_track(xy, bearing)
    print(f"\n  {'':<24}{'downrange':>22}  {'crossrange':>22}")
    print(f"  {'input':<24}{'km/sigma':>11}{'share':>11}  {'km/sigma':>11}{'share':>11}")
    x = standardize(z)
    s_d, s_c = sensitivity(x, dc[:, 0]), sensitivity(x, dc[:, 1])
    order = np.argsort(-(s_d["share"] + s_c["share"]))
    for j in order:
        print(f"  {SCALARS[j]:<24}{s_d['beta_km'][j]:+11.3f}{s_d['share'][j]:11.1%}"
              f"  {s_c['beta_km'][j]:+11.3f}{s_c['share'][j]:11.1%}")
    print(f"  {'profiles + nonlinear':<24}{'':>11}{s_d['residual_share']:11.1%}"
          f"  {'':>11}{s_c['residual_share']:11.1%}")
    return {"name": name, "xy": xy, "fit": fit, "miss_km": miss}


def _angle_between(a_deg: float, b_deg: float) -> float:
    """angle between two lines, 0-90"""
    d = abs(a_deg - b_deg) % 180
    return min(d, 180 - d)


def compare(found: dict) -> None:
    """ours vs ops"""
    print("\nvs ops")
    print(f"  {'':<16}{'center E, N km':>20}{'miss':>8}{'99% axes km':>18}{'km^2':>8}")
    for case, ops in OPS.items():
        e, n = east_north_km(*ops["lat_lon"], TARGET_LAT_DEG, TARGET_LON_DEG)
        a, b = ops["axes_km"]
        print(f"  {case + ' ops':<16}{e:+9.2f}, {n:+7.2f}  {np.hypot(e, n):6.2f}"
              f"{a:9.1f} x {b:5.1f}{np.pi * a * b / 4:8.0f}")
        if case in found:
            f = found[case]["fit"]
            print(f"  {case + ' ours':<16}{f['mu'][0]:+9.2f}, {f['mu'][1]:+7.2f}  {found[case]['miss_km']:6.2f}"
                  f"{f['major_km']:9.1f} x {f['minor_km']:5.1f}{f['area_km2']:8.0f}")
    if {"pre_entry", "revised"} <= found.keys():
        ours = 1 - found["revised"]["fit"]["area_km2"] / found["pre_entry"]["fit"]["area_km2"]
        print(f"  area cut pre_entry -> revised: ours {ours:.0%}, ops {OPS_AREA_REDUCTION:.0%}")


def paired_report(a: str, b: str, rng: np.random.Generator, n: int = BOOTSTRAP_N) -> dict | None:
    """what changed from a to b, run by run, with 95% intervals"""
    if not all((OUT / f / "results.csv").exists() for f in (a, b)):
        return None
    pa, pb = (pl.read_csv(OUT / f / "plan.csv").drop("param.case") for f in (a, b))
    if not pa.equals(pb):
        print(f"\n{a} and {b} weren't flown on the same seeds, no paired report")
        return None
    xa, xb = paired_landings(a, b)
    if len(xa) < 3:
        return None
    d = xb - xa
    m_e, e_lo, e_hi = mean_ci(d[:, 0])
    m_n, n_lo, n_hi = mean_ci(d[:, 1])
    size = np.hypot(d[:, 0], d[:, 1])
    print(f"\npaired {a} -> {b}, {len(d)} runs that landed in both")
    print(f"  mean shift {m_e:+.3f} E ({e_lo:+.3f} to {e_hi:+.3f}), {m_n:+.3f} N ({n_lo:+.3f} to {n_hi:+.3f}) km, "
          f"{np.hypot(m_e, m_n):.2f} km at {np.degrees(np.arctan2(m_e, m_n)) % 360:.0f} deg")
    print(f"  one run moves {np.median(size):.2f} km (median), 95% of runs {np.percentile(size, 2.5):.2f}-"
          f"{np.percentile(size, 97.5):.2f} km")

    # area cut: resample runs, the same picks in both campaigns
    cut = 1 - fit_ellipse(xb)["area_km2"] / fit_ellipse(xa)["area_km2"]
    picks = rng.integers(0, len(d), size=(n, len(d)))
    paired_cuts = [1 - fit_ellipse(xb[p])["area_km2"] / fit_ellipse(xa[p])["area_km2"] for p in picks]
    other = rng.integers(0, len(d), size=(n, len(d)))
    loose_cuts = [1 - fit_ellipse(xb[q])["area_km2"] / fit_ellipse(xa[p])["area_km2"] for p, q in zip(picks, other)]
    lo, hi = np.percentile(paired_cuts, [2.5, 97.5])
    u_lo, u_hi = np.percentile(loose_cuts, [2.5, 97.5])
    print(f"  99% area cut {cut:.1%} ({lo:.1%}-{hi:.1%} paired, {u_lo:.1%}-{u_hi:.1%} if the seeds weren't shared)")
    return {"shift": (m_e, m_n), "cut": cut, "cut_ci": (lo, hi), "loose_ci": (u_lo, u_hi)}


def self_test(rng: np.random.Generator) -> None:
    """known-answer test"""
    z = rng.standard_normal((20_000, 2))
    b = np.radians(30.0)
    along, across = np.array([np.sin(b), np.cos(b)]), np.array([np.cos(b), -np.sin(b)])
    xy = 2.0 * z[:, :1] * along + 1.0 * z[:, 1:] * across
    fit = fit_ellipse(xy)
    inside, k_emp = coverage(xy, fit)
    slopes = sensitivity(z, to_track(xy, 30.0)[:, 0])["beta_km"]
    ok = (abs(fit["major_km"] - 2 * K99 * 2) < 0.2 and abs(fit["minor_km"] - 2 * K99) < 0.1
          and _angle_between(fit["major_bearing_deg"], 30.0) < 1.0 and abs(inside - 0.99) < 0.003
          and abs(k_emp - K99) < 0.05 and np.allclose(slopes, [2.0, 0.0], atol=1e-9))
    print(f"self-test {'ok' if ok else 'FAIL'}: {fit['major_km']:.2f} x {fit['minor_km']:.2f} km at "
          f"{fit['major_bearing_deg']:.1f} deg (expect 12.14 x 6.07 at 30)")

    # the same runs shifted by (1, 2) km plus a little noise: the interval holds the shift
    a = xy[:2000]
    b = a + np.array([1.0, 2.0]) + 0.1 * rng.standard_normal(a.shape)
    m_e, e_lo, e_hi = mean_ci(b[:, 0] - a[:, 0])
    m_n, n_lo, n_hi = mean_ci(b[:, 1] - a[:, 1])
    loose = 2 * 1.96 * np.sqrt((np.var(a[:, 0], ddof=1) + np.var(b[:, 0], ddof=1)) / len(a))  # two separate clouds
    ok = e_lo < 1.0 < e_hi and n_lo < 2.0 < n_hi and (e_hi - e_lo) < 0.2 * loose
    print(f"paired self-test {'ok' if ok else 'FAIL'}: shift {m_e:.3f}, {m_n:.3f} (expect 1, 2), "
          f"interval {e_hi - e_lo:.3f} km vs {loose:.3f} unpaired")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    self_test(rng)
    bearing = track_bearing_deg()
    print(f"track bearing {bearing:.1f} deg")
    # CASE=FOLDER or FOLDER
    pairs = [arg.partition("=")[::2] for arg in sys.argv[1:]]
    campaigns = {case: folder or case for case, folder in pairs} or DEFAULT_CAMPAIGNS
    found = {}
    for case, folder in campaigns.items():
        result = analyze(folder, rng, bearing)
        if result:
            found[case] = result
    if found:
        compare(found)
    if {"pre_entry", "revised"} <= campaigns.keys():
        paired_report(campaigns["pre_entry"], campaigns["revised"], rng)
