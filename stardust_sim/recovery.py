"""recovery exercise: score search areas

    uv run python -m stardust_sim.recovery
"""

import pathlib

import numpy as np
import polars as pl

from . import ellipse as E
from . import forecast as F
from .check import (
    east_north_km,
    TARGET_LAT_DEG, TARGET_LON_DEG,
    REAL_LAT_DEG, REAL_LON_DEG,
)

ROOT = pathlib.Path(__file__).parent.parent
OUT = ROOT / "out" / "forecast"
BOUNDARY = ROOT / "data" / "recovery_boundary.csv"  # ASSUMPTION: 80 x 40 km along the track, on the target

FORECASTS = {"pre-entry": "pre_entry_10k", "revised": "revised_10k"}  # search areas: before / after the balloon
TRUTHS = {"storm": "truth_storm_2k", "weakened": "truth_weakened_2k"}
CONFIDENCES = (0.5, 0.9, 0.99)
BOOT_N = 1000  # resamples for the area intervals


def load_polygon(path: pathlib.Path) -> np.ndarray:
    """polygon corners (km east/north) from a csv"""
    lines = [line for line in pathlib.Path(path).read_text().splitlines() if line and not line.startswith("#")]
    names = lines[0].split(",")
    values = np.loadtxt(lines[1:], delimiter=",", ndmin=2)
    col = {name: values[:, i] for i, name in enumerate(names)}
    if "east_km" in col and "north_km" in col:
        poly = np.column_stack([col["east_km"], col["north_km"]])
    elif "lat_deg" in col and "lon_deg_e" in col:
        poly = np.array([east_north_km(la, lo - 360.0 if lo > 180 else lo, TARGET_LAT_DEG, TARGET_LON_DEG)
                         for la, lo in zip(col["lat_deg"], col["lon_deg_e"])])
    else:
        raise ValueError(f"{path}: needs columns east_km,north_km or lat_deg,lon_deg_e; got {names}")
    if len(poly) > 3 and np.allclose(poly[0], poly[-1]):
        poly = poly[:-1]
    if len(poly) < 3:
        raise ValueError(f"{path}: a polygon needs at least 3 corners")
    return poly


def polygon_area_km2(poly: np.ndarray) -> float:
    """shoelace area"""
    x, y = poly[:, 0], poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)))


def inside_polygon(poly: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """true for points inside"""
    xy = np.atleast_2d(xy)
    x, y = xy[:, :1], xy[:, 1:]
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    spans = (y0 > y) != (y1 > y)                     # edge straddles the point's row
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = x0 + (y - y0) * (x1 - x0) / (y1 - y0)  # where the edge meets that row
    return ((spans & (x < cross)).sum(axis=1) % 2) == 1  # odd crossings = inside


def landings(folder: str) -> np.ndarray | None:
    """east/north of every landed run"""
    if not (E.OUT / folder / "results.csv").exists():
        return None
    df = pl.read_csv(E.OUT / folder / "results.csv", infer_schema_length=None)
    landed = df.filter((pl.col("status") == "ok") & pl.col("landed").fill_null(False))
    return landed.select(["e_km", "n_km"]).to_numpy()


def real_landing() -> np.ndarray:
    return np.array(east_north_km(REAL_LAT_DEG, REAL_LON_DEG, TARGET_LAT_DEG, TARGET_LON_DEG))


def share(hits: np.ndarray) -> str:
    """k/n with a 95% interval"""
    k, n = int(hits.sum()), len(hits)
    lo, hi = E.wilson(k, n)
    return f"{k}/{n} = {k / n:6.1%} ({lo:.1%}-{hi:.1%})"


def ellipse_area_km2(fit: dict, k: float) -> float:
    """ellipse area at size k"""
    return float(np.pi * k**2 * np.sqrt(np.linalg.det(fit["cov"])))


def area_at_confidence(fit: dict, truth: np.ndarray, p: float) -> tuple[float, float]:
    """grow the ellipse until it holds share p"""
    k = float(np.quantile(E.mahalanobis(truth, fit), p))
    return k, ellipse_area_km2(fit, k)


def area_at_same_confidence_as(poly: np.ndarray, fit: dict, xy: np.ndarray) -> tuple[float, float, float]:
    """polygon area vs ellipse area at the same share"""
    p = float(inside_polygon(poly, xy).mean())
    k = np.sqrt(-2.0 * np.log(max(1.0 - p, 1e-12)))  # the 2-D Gaussian ellipse holding share p
    return p, polygon_area_km2(poly), ellipse_area_km2(fit, k)


def boot_area(forecast: np.ndarray, truth: np.ndarray, p: float, rng: np.random.Generator) -> tuple[float, float]:
    """95% interval on the area that holds share p, resampling both clouds"""
    areas = []
    for _ in range(BOOT_N):
        fit = E.fit_ellipse(forecast[rng.integers(0, len(forecast), len(forecast))])
        areas.append(area_at_confidence(fit, truth[rng.integers(0, len(truth), len(truth))], p)[1])
    lo, hi = np.percentile(areas, [2.5, 97.5])
    return float(lo), float(hi)


def boot_ratio(pre: np.ndarray, rev: np.ndarray, truth: np.ndarray, p: float, paired: bool,
               rng: np.random.Generator) -> tuple[float, float]:
    """95% interval on pre-entry / revised area; paired runs get the same picks"""
    ratios = []
    for _ in range(BOOT_N):
        i = rng.integers(0, len(pre), len(pre))
        j = i if paired else rng.integers(0, len(rev), len(rev))
        t = truth[rng.integers(0, len(truth), len(truth))]
        a_pre = area_at_confidence(E.fit_ellipse(pre[i]), t, p)[1]
        ratios.append(a_pre / area_at_confidence(E.fit_ellipse(rev[j]), t, p)[1])
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return float(lo), float(hi)


def story() -> list[str]:
    """the delayed-weather story + map"""
    real = real_landing()
    rng = np.random.default_rng(1)
    boundary = load_polygon(BOUNDARY)
    clouds = {name: xy for name, folder in FORECASTS.items() if (xy := landings(folder)) is not None}
    fits = {name: E.fit_ellipse(xy) for name, xy in clouds.items()}
    truths = {name: xy for name, folder in TRUTHS.items() if (xy := landings(folder)) is not None}
    lines = ["recovery: search areas before and after the balloon", ""]
    release, search = F.current(F.RELEASE_S), F.current(F.SEARCH_S)
    lo, hi = F.age_h(search, F.SEARCH_S)
    lines.append(f"release (E-4 h) saw {release.name}; search (entry) used {search.name}, data {lo:.1f}-{hi:.1f} h old")
    lines.append("")
    missing = [f for f in FORECASTS.values() if f not in {FORECASTS[n] for n in fits}] + \
              [f for n, f in TRUTHS.items() if n not in truths]
    if missing:
        lines.append(f"  skipped (no results): {', '.join('mc/out/' + m for m in missing)}")
        lines.append("")

    lines.append(f"boundary {polygon_area_km2(boundary):.0f} km^2")
    for name, folder in {**FORECASTS, **TRUTHS}.items():
        xy = landings(folder)
        if xy is not None:
            lines.append(f"  {name:<16}{share(inside_polygon(boundary, xy))}")
    lines.append(f"  {'real landing':<16}{'inside' if inside_polygon(boundary, real)[0] else 'OUTSIDE'}")
    lines.append("")

    lines.append("99% search areas, share of truth inside")
    head = f"  {'':<12}{'km^2':>10}" + "".join(f"{t:>34}" for t in truths) + f"{'real':>20}"
    lines.append(head)
    for name, fit in fits.items():
        cells = "".join(f"{share(E.mahalanobis(xy, fit) <= fit['k']):>34}" for xy in truths.values())
        d_real = float(E.mahalanobis(real, fit)[0])
        lines.append(f"  {name:<12}{fit['area_km2']:10.0f}{cells}"
                     f"{f'd {d_real:.2f} ' + ('in' if d_real <= fit['k'] else 'OUT'):>20}")
    lines.append("")

    lines.append("km^2 to hold p of the truth (95% interval)")
    for t_name, xy in truths.items():
        lines.append(f"  {t_name} truth")
        for p in CONFIDENCES:
            cells = "".join(f"{name:>12} {area_at_confidence(fit, xy, p)[1]:6.0f} ({{:.0f}}-{{:.0f}})"
                            .format(*boot_area(clouds[name], xy, p, rng)) for name, fit in fits.items())
            lines.append(f"    p={p:.0%}{cells}")
    if fits:
        cells = "  ".join(f"{name} {ellipse_area_km2(fit, float(E.mahalanobis(real, fit)[0])):6.0f}"
                          for name, fit in fits.items())
        lines.append(f"  {'real landing':<16}   {cells}")
    if {"pre-entry", "revised"} <= fits.keys():
        lines.append("")
        pre_plan, rev_plan = (pl.read_csv(E.OUT / FORECASTS[n] / "plan.csv").drop("param.case")
                              for n in ("pre-entry", "revised"))
        paired = pre_plan.equals(rev_plan)
        if paired:
            pre, rev = E.paired_landings(FORECASTS["pre-entry"], FORECASTS["revised"])
        else:
            pre, rev = clouds["pre-entry"], clouds["revised"]
        lines.append(f"pre-entry / revised area (above 1: balloon helped), 95% interval, "
                     f"{'paired runs' if paired else 'not paired'}")
        for t_name, xy in truths.items():
            cells = []
            for p in CONFIDENCES:
                r = area_at_confidence(fits["pre-entry"], xy, p)[1] / area_at_confidence(fits["revised"], xy, p)[1]
                lo, hi = boot_ratio(pre, rev, xy, p, paired, rng)
                cells.append(f"p={p:.0%}: x{r:.2f} ({lo:.2f}-{hi:.2f})")
            lines.append(f"  {t_name + ' truth':<16}{', '.join(cells)}")
        a_pre = ellipse_area_km2(fits["pre-entry"], float(E.mahalanobis(real, fits["pre-entry"])[0]))
        a_rev = ellipse_area_km2(fits["revised"], float(E.mahalanobis(real, fits["revised"])[0]))
        lines.append(f"  {'real landing':<16}x{a_pre / a_rev:.2f}")
    return lines


def self_test(rng: np.random.Generator) -> bool:
    """known-answer test"""
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    area_ok = abs(polygon_area_km2(square) - 1.0) < 1e-12
    inside_ok = list(inside_polygon(square, np.array([[0.5, 0.5], [1.5, 0.5], [-0.1, 0.9]]))) == [True, False, False]
    cloud = rng.multivariate_normal([0, 0], [[4.0, 1.0], [1.0, 1.0]], 20_000)
    fit = E.fit_ellipse(cloud)
    k99, a99 = area_at_confidence(fit, cloud, 0.99)       # a forecast that matches the truth...
    match_ok = abs(k99 / E.K99 - 1) < 0.02 and abs(a99 / fit["area_km2"] - 1) < 0.04  # ...needs its own 99% ellipse
    shifted = cloud + np.array([3.0, 0.0])                # the same truth, 3 km off
    shift_ok = area_at_confidence(fit, shifted, 0.99)[1] > 1.5 * a99  # a wrong center costs area
    outline = E.ellipse_outline(fit, n=721)[:-1]          # the 99% ellipse as a polygon (720 corners)
    p, a_poly, a_same = area_at_same_confidence_as(outline, fit, cloud)
    poly_ok = abs(p - 0.99) < 0.005 and abs(a_poly / a_same - 1) < 0.1
    ok = area_ok and inside_ok and match_ok and shift_ok and poly_ok
    print(f"self-test {'ok' if ok else 'FAIL'}: k {k99:.3f} (expect {E.K99:.3f}), polygon holds {p:.3f}")
    return ok


if __name__ == "__main__":
    if not self_test(np.random.default_rng(0)):
        raise SystemExit("self-test failed")
    text = story()
    print("\n".join(text))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "recovery_report.txt").write_text("\n".join(text) + "\n")
    print(f"\nsaved {(OUT / 'recovery_report.txt').relative_to(ROOT)}")
