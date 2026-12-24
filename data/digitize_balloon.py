"""balloon + GRAM winds and density spread from NTRS 20060028186 p. 6"""

import io
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pypdf import PdfReader

URL = "https://ntrs.nasa.gov/api/citations/20060028186/downloads/20060028186.pdf"
HERE = Path(__file__).resolve().parent
PAGE = 6
IMAGE_INDEX = {"east": 1, "north": 2}  # position in pypdf's page.images
IMAGE_SIZE = (954, 766)  # width, height in pixels

# calibration (primer)
X_ZERO_PX = {"east": 457.5, "north": 577.3}  # column of 0 m/s
PX_PER_MPS = 5.98
Y_ZERO_KM_PX = 676.65  # row of 0 km
PX_PER_KM = 22.0
AXIS_MPS = {"east": (-60, 80), "north": (-80, 60)}  # printed axis limits, gridlines every 20 m/s

OPEN_PX = 4
SMOOTH_ROWS = 2
GRID_STEP_M = 100.0
VALIDATE_TOL_MPS = 3.0

# GRAM nominal line seeds (picked by eye)
GRAM_SEEDS = {
    "east": [((528, 536.0), 0.0, 19.5), ((214, 496.0), 19.5, 30.0)],  # 6.76 km +13.1 m/s; 21.03 km +6.4
    "north": [((520, 536.0), 0.0, 30.0)],
}
GRAM_FIT_ROWS = 60
GRAM_TOL_PX = 2.0
GRAM_GROW_PX = 0.25
GRAM_MAX_GAP_ROWS = 80
GRAM_MAX_WIDTH_PX = 8
LOCAL_MEDIAN_ROWS = 15
LOCAL_TOL_PX = 1.5
CLEAN_WINDOW_ROWS = 45
CLEAN_MIN_FRACTION = 0.5
ENVELOPE_TOL_MPS = 1.5


# density plot (page 6 image [0])
DENSITY_IMAGE_INDEX = 0
DENSITY_IMAGE_SIZE = (953, 766)
DENSITY_X0_PX = 96.5            # column of ratio 0.7 (the left frame)
DENSITY_PX_PER_UNIT = (930.0 - 96.5) / 0.6
DENSITY_Y0_PX = 676.5           # row of 0 km
DENSITY_PX_PER_KM = (676.5 - 16.0) / 80.0    # ~8.256
DENSITY_ONE_PX = DENSITY_X0_PX + 0.3 * DENSITY_PX_PER_UNIT  # column of ratio 1.0 (~513.3)
DENSITY_GRID_STEP_M = 500.0

FRAME_COLS = {"wind": (102, 932), "density": (101, 926)}  # dash pixels must lie inside the plot frame
TRACE_GUARD_PX = 3
ENVELOPE_OUTSIDE_MAX = 0.01

def px_to_km(y):
    return (Y_ZERO_KM_PX - y) / PX_PER_KM


def px_to_mps(x, axis: str):
    return (x - X_ZERO_PX[axis]) / PX_PER_MPS


def load_plots(pdf_path: Path) -> dict[str, np.ndarray]:
    """the two wind plots as RGB arrays"""
    images = PdfReader(pdf_path).pages[PAGE - 1].images
    plots = {}
    for axis, i in IMAGE_INDEX.items():
        img = Image.open(io.BytesIO(images[i].data)).convert("RGB")
        if img.size != IMAGE_SIZE:
            raise RuntimeError(f"{axis} plot is {img.size}, expected {IMAGE_SIZE}: wrong image or PDF")
        plots[axis] = np.asarray(img).astype(int)
    return plots


def check_calibration(rgb: np.ndarray, axis: str) -> bool:
    """compare the calibration with the plot's own gridlines"""
    dark = (rgb.sum(-1) < 300) & (np.abs(rgb[..., 0] - rgb[..., 2]) < 40)  # dark and not red/blue
    col_count = dark[30:660].sum(0)  # skip the tick labels below the plot
    row_count = dark[:, 110:920].sum(1)  # skip the labels left of the plot

    def residual(counts, predicted):
        lo, hi = int(np.floor(predicted)) - 3, int(np.ceil(predicted)) + 3
        best = lo + int(np.argmax(counts[lo : hi + 1]))
        return best - predicted

    lo, hi = AXIS_MPS[axis]
    rx = [residual(col_count, X_ZERO_PX[axis] + v * PX_PER_MPS) for v in range(lo, hi + 1, 20)]
    ry = [residual(row_count, Y_ZERO_KM_PX - k * PX_PER_KM) for k in range(0, 31, 5)]
    worst = max(np.abs(rx).max(), np.abs(ry).max())
    ok = worst <= 1.5
    print(f"{'ok' if ok else 'FAIL'} {axis} calibration, worst {worst:.1f} px")
    return ok


def red_mask(rgb: np.ndarray) -> np.ndarray:
    """red pixels, including anti-aliased edges"""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (r > 150) & (g < 110) & (b < 110) & (r - g > 80)


def opening(mask: np.ndarray, k: int) -> np.ndarray:
    """erase anything thinner than k px (erode then dilate)"""
    h, w = mask.shape
    padded = np.pad(mask, ((0, k - 1), (0, k - 1)))
    eroded = np.ones_like(mask)
    for dy in range(k):
        for dx in range(k):
            eroded &= padded[dy : dy + h, dx : dx + w]
    padded = np.pad(eroded, ((k - 1, 0), (k - 1, 0)))
    dilated = np.zeros_like(mask)
    for dy in range(k):
        for dx in range(k):
            dilated |= padded[dy : dy + h, dx : dx + w]
    return dilated


def runs(row: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) column of each run of set pixels in a row"""
    idx = np.flatnonzero(row)
    if len(idx) == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate(([idx[0]], idx[breaks + 1]))
    ends = np.concatenate((idx[breaks], [idx[-1]]))
    return list(zip(starts.tolist(), ends.tolist()))


def trace(mask: np.ndarray, top_row: int, tol: float = 12.0, max_gap: int = 15):
    """follow the trace up from its lowest row: rows, centres, widths"""
    filled = np.flatnonzero(mask.any(axis=1))
    bottom = int(filled.max())
    first = max(runs(mask[bottom]), key=lambda r: r[1] - r[0])  # start on the widest stretch
    rows, centres, widths = [bottom], [(first[0] + first[1]) / 2], [first[1] - first[0] + 1]
    gap = 0
    for y in range(bottom - 1, top_row - 1, -1):
        near = [r for r in runs(mask[y]) if abs((r[0] + r[1]) / 2 - centres[-1]) <= tol + 2 * gap]
        if not near:
            gap += 1
            if gap > max_gap:
                break
            continue
        r = min(near, key=lambda r: abs((r[0] + r[1]) / 2 - centres[-1]))
        rows.append(y)
        centres.append((r[0] + r[1]) / 2)
        widths.append(r[1] - r[0] + 1)
        gap = 0
    return np.array(rows), np.array(centres), np.array(widths, dtype=float)


def smooth(rows: np.ndarray, values: np.ndarray, half: int) -> np.ndarray:
    """moving average over +-half rows"""
    out = np.empty_like(values)
    for i, y in enumerate(rows):
        near = np.abs(rows - y) <= half
        out[i] = values[near].mean()
    return out


def digitize(rgb: np.ndarray, axis: str):
    """one plot -> height, wind, width"""
    mask = opening(red_mask(rgb), OPEN_PX)
    rows, centres, widths = trace(mask, top_row=int(np.floor(Y_ZERO_KM_PX - 30 * PX_PER_KM)))
    centres_s = smooth(rows, centres, SMOOTH_ROWS)
    h_m = px_to_km(rows) * 1000.0
    order = np.argsort(h_m)  # np.interp needs ascending heights
    wind = px_to_mps(centres_s, axis)
    return h_m[order], wind[order], (widths / PX_PER_MPS)[order], (rows, centres_s)


def blue_mask(rgb: np.ndarray) -> np.ndarray:
    """blue GRAM profiles"""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (b > 150) & (r < 120) & (g < 120)


def thin_centres(row: np.ndarray, max_width: int) -> list[float]:
    """centres of thin blue runs in one row"""
    return [(a + b) / 2 for a, b in runs(row) if b - a + 1 <= max_width]


def track_smooth(mask: np.ndarray, seed: tuple[int, float], step: int) -> dict[int, float]:
    """follow a thin smooth line from seed with a quadratic fit"""
    top = int(np.floor(Y_ZERO_KM_PX - 30 * PX_PER_KM))
    bottom = int(np.floor(Y_ZERO_KM_PX))
    pts = [seed]
    gap = 0
    y = seed[0] + step
    while top <= y <= bottom:
        recent = np.array(pts[-GRAM_FIT_ROWS:])
        if len(recent) < 10:
            pred = pts[-1][1]
        else:
            degree = 2 if len(recent) >= 25 else 1
            pred = np.polyval(np.polyfit(recent[:, 0], recent[:, 1], degree), y)
        window = GRAM_TOL_PX + GRAM_GROW_PX * gap
        near = [c for c in thin_centres(mask[y], GRAM_MAX_WIDTH_PX) if abs(c - pred) <= window]
        if near:
            pts.append((y, min(near, key=lambda c: abs(c - pred))))
            gap = 0
        else:
            gap += 1
            if gap > GRAM_MAX_GAP_ROWS:
                break
        y += step
    return dict(pts)


def drop_outliers(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """true where a point is close to the median of its neighbours"""
    keep = np.ones(len(rows), dtype=bool)
    for i, y in enumerate(rows):
        near = np.abs(rows - y) <= LOCAL_MEDIAN_ROWS
        keep[i] = abs(cols[i] - np.median(cols[near])) <= LOCAL_TOL_PX
    return keep


def envelope_midpoints(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """midpoint between the two dashed 3 sigma lines, per row"""
    red = red_mask(rgb)
    dashes = red & ~opening(red, OPEN_PX)
    rows, mids = [], []
    for y in range(int(np.floor(Y_ZERO_KM_PX - 30 * PX_PER_KM)), int(np.floor(Y_ZERO_KM_PX)) + 1):
        cols = np.flatnonzero(dashes[y - 3 : y + 4].any(axis=0))
        cols = cols[(cols > 102) & (cols < 932)]  # inside the plot frame
        if len(cols) >= 2 and cols.max() - cols.min() > 40:  # two separate boundaries, not one dash
            rows.append(y)
            mids.append((cols.min() + cols.max()) / 2)
    return np.array(rows), np.array(mids)


def digitize_gram(rgb: np.ndarray, axis: str) -> dict:
    """GRAM nominal for one plot"""
    mask = blue_mask(rgb)

    found: dict[int, float] = {}
    for seed, lo_km, hi_km in GRAM_SEEDS[axis]:
        for step in (-1, 1):
            for y, x in track_smooth(mask, seed, step).items():
                if lo_km <= px_to_km(y) < hi_km:
                    found[y] = x
    rows = np.array(sorted(found))
    cols = np.array([found[y] for y in rows])
    keep = drop_outliers(rows, cols)
    rows, cols = rows[keep], cols[keep]

    lowest_seed = max(seed[0] for seed, _, _ in GRAM_SEEDS[axis])
    have = np.zeros(rgb.shape[0], dtype=bool)
    have[rows] = True
    cut = int(rows.max())
    for y in range(lowest_seed + CLEAN_WINDOW_ROWS, int(rows.max()) + 1):
        if have[y - CLEAN_WINDOW_ROWS : y].mean() < CLEAN_MIN_FRACTION:
            cut = y - CLEAN_WINDOW_ROWS
            break
    rows, cols = rows[rows <= cut], cols[rows <= cut]

    env_rows, env_mids = envelope_midpoints(rgb)
    both = (env_rows >= rows.min()) & (env_rows <= cut)
    trace_at_env = np.interp(env_rows[both], rows, cols)
    diff_mps = (env_mids[both] - trace_at_env) / PX_PER_MPS
    offset_mps = float(np.median(diff_mps))
    q25, q75 = np.percentile(diff_mps, [25, 75])

    below = env_rows > cut
    bottom_rows = env_rows[below]
    bottom_cols = env_mids[below] - offset_mps * PX_PER_MPS

    resid = cols - np.array([np.median(cols[np.abs(rows - y) <= LOCAL_MEDIAN_ROWS]) for y in rows])
    unc_trace = float(np.hypot(np.sqrt(np.mean(resid**2)), 1.0) / PX_PER_MPS)
    unc_env = float(max(np.hypot((q75 - q25) / 2, 1.0 / PX_PER_MPS), 0.5))

    all_rows = np.concatenate([rows, bottom_rows])
    all_cols = np.concatenate([cols, bottom_cols])
    all_unc = np.concatenate([np.full(len(rows), unc_trace), np.full(len(bottom_rows), unc_env)])
    h_m = px_to_km(all_rows) * 1000.0
    order = np.argsort(h_m)  # ascending heights for np.interp

    jump = (float(px_to_mps(bottom_cols[0], axis) - px_to_mps(cols[-1], axis))
            if len(bottom_rows) else float("nan"))
    ok = abs(offset_mps) <= ENVELOPE_TOL_MPS
    print(f"{'ok' if ok else 'FAIL'} gram {axis} trace vs envelope {offset_mps:+.2f} m/s, handover step {jump:+.2f}")
    return {
        "h_m": h_m[order],
        "wind": px_to_mps(all_cols, axis)[order],
        "unc": all_unc[order],
        "traced_px": (rows, cols),
        "envelope_px": (bottom_rows, bottom_cols),
    }


def density_px_to_km(y):
    return (DENSITY_Y0_PX - y) / DENSITY_PX_PER_KM


def px_to_ratio(x):
    return 0.7 + (x - DENSITY_X0_PX) / DENSITY_PX_PER_UNIT


def load_density_plot(pdf_path: Path) -> np.ndarray:
    """density ratio plot as RGB"""
    images = PdfReader(pdf_path).pages[PAGE - 1].images
    img = Image.open(io.BytesIO(images[DENSITY_IMAGE_INDEX].data)).convert("RGB")
    if img.size != DENSITY_IMAGE_SIZE:
        raise RuntimeError(f"density plot is {img.size}, expected {DENSITY_IMAGE_SIZE}: wrong image or PDF")
    return np.asarray(img).astype(int)


def check_density_calibration(rgb: np.ndarray) -> bool:
    """density plot calibration vs its gridlines"""
    dark = (rgb.sum(-1) < 300) & (np.abs(rgb[..., 0] - rgb[..., 2]) < 40)
    col_count = dark[30:660].sum(0)
    row_count = dark[:, 110:920].sum(1)

    def residual(counts, predicted):
        lo, hi = int(np.floor(predicted)) - 3, int(np.ceil(predicted)) + 3
        return lo + int(np.argmax(counts[lo : hi + 1])) - predicted

    rx = [residual(col_count, DENSITY_X0_PX + (r - 0.7) * DENSITY_PX_PER_UNIT) for r in np.arange(0.7, 1.31, 0.1)]
    ry = [residual(row_count, DENSITY_Y0_PX - k * DENSITY_PX_PER_KM) for k in range(0, 81, 10)]
    worst = max(np.abs(rx).max(), np.abs(ry).max())
    ok = worst <= 1.5
    print(f"{'ok' if ok else 'FAIL'} density calibration, worst {worst:.1f} px")
    return ok


def dilate(mask: np.ndarray, k: int) -> np.ndarray:
    """grow set pixels by k"""
    h, w = mask.shape
    padded = np.pad(mask, k)
    out = np.zeros_like(mask)
    for dy in range(2 * k + 1):
        for dx in range(2 * k + 1):
            out |= padded[dy : dy + h, dx : dx + w]
    return out


def dash_mask(rgb: np.ndarray, thick_trace: bool) -> np.ndarray:
    """the red dashed 3 sigma lines without the balloon trace"""
    red = red_mask(rgb)
    if not thick_trace:
        return red
    return red & ~dilate(opening(red, OPEN_PX), TRACE_GUARD_PX)


def envelope_bounds(dashes: np.ndarray, divider: np.ndarray, frame_cols: tuple[int, int]):
    """left/right dashed boundary per row, gaps filled"""
    ys, xs = np.nonzero(dashes)
    inside = (xs > frame_cols[0]) & (xs < frame_cols[1])
    ys, xs = ys[inside], xs[inside]
    is_left = xs < divider[ys]
    all_rows = np.arange(dashes.shape[0])
    out, coverage = [], []
    for side in (is_left, ~is_left):
        rows = np.unique(ys[side])
        cols = np.array([np.median(xs[side & (ys == y)]) for y in rows])
        keep = drop_outliers(rows, cols)
        rows, cols = rows[keep], cols[keep]
        out.append(np.interp(all_rows, rows, cols))
        coverage.append((int(rows.min()), int(rows.max())))
    return out[0], out[1], coverage


def outside_fraction(rgb: np.ndarray, left: np.ndarray, right: np.ndarray, rows: range) -> float:
    """share of blue pixels outside the envelope (should be ~0)"""
    ys, xs = np.nonzero(blue_mask(rgb))
    sel = (ys >= rows.start) & (ys < rows.stop)
    ys, xs = ys[sel], xs[sel]
    return float(np.mean((xs < left[ys]) | (xs > right[ys])))


def gram_wind_spread(rgb: np.ndarray, axis: str, gram_axis: dict) -> dict:
    """sigma(h) for one wind plot"""
    rows = np.concatenate([gram_axis["traced_px"][0], gram_axis["envelope_px"][0]])
    cols = np.concatenate([gram_axis["traced_px"][1], gram_axis["envelope_px"][1]])
    order = np.argsort(rows)
    divider = np.interp(np.arange(rgb.shape[0]), rows[order], cols[order])

    left, right, coverage = envelope_bounds(dash_mask(rgb, thick_trace=True), divider, FRAME_COLS["wind"])
    sigma = (right - left) / (6 * PX_PER_MPS)
    mid = px_to_mps((left + right) / 2, axis)

    top = max(c[0] for c in coverage)  # rows both sides really cover
    bottom = min(c[1] for c in coverage)
    frac = outside_fraction(rgb, left, right, range(top, bottom + 1))
    ok = frac <= ENVELOPE_OUTSIDE_MAX
    print(f"{'ok' if ok else 'FAIL'} gram {axis} 3-sigma lines, {frac:.2%} outside")
    return {"left": left, "right": right, "sigma": sigma, "mid": mid, "coverage": (top, bottom)}


def gram_density_spread(rgb: np.ndarray) -> dict:
    """sigma(h) of the density ratio"""
    divider = np.full(rgb.shape[0], DENSITY_ONE_PX)
    left, right, coverage = envelope_bounds(dash_mask(rgb, thick_trace=False), divider, FRAME_COLS["density"])
    sigma = (right - left) / (6 * DENSITY_PX_PER_UNIT)
    mid = px_to_ratio((left + right) / 2)
    top = max(c[0] for c in coverage)
    bottom = min(c[1] for c in coverage)
    frac = outside_fraction(rgb, left, right, range(top, bottom + 1))
    ok = frac <= ENVELOPE_OUTSIDE_MAX
    print(f"{'ok' if ok else 'FAIL'} density 3-sigma lines, {frac:.2%} outside")
    return {"left": left, "right": right, "sigma": sigma, "mid": mid, "coverage": (top, bottom)}


def main() -> None:
    if len(sys.argv) > 1:
        pdf = Path(sys.argv[1])
    else:
        pdf = Path(tempfile.mkdtemp()) / "20060028186.pdf"
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, pdf)
    plots = load_plots(pdf)

    if not all([check_calibration(plots[a], a) for a in IMAGE_INDEX]):
        raise RuntimeError("calibration off, wrong image?")

    traced = {a: digitize(plots[a], a) for a in IMAGE_INDEX}

    lo = max(traced[a][0].min() for a in traced)
    hi = min(traced[a][0].max() for a in traced)
    grid = np.arange(np.ceil(lo / GRID_STEP_M) * GRID_STEP_M, hi + 1e-9, GRID_STEP_M)
    east = np.interp(grid, traced["east"][0], traced["east"][1])
    north = np.interp(grid, traced["north"][0], traced["north"][1])
    east_w = np.interp(grid, traced["east"][0], traced["east"][2])
    north_w = np.interp(grid, traced["north"][0], traced["north"][2])

    primer = np.loadtxt(HERE / "balloon_winds_primer.csv", delimiter=",", skiprows=1)
    worst = 0.0
    for h, e_p, n_p in primer:
        e, n = np.interp(h, grid, east), np.interp(h, grid, north)
        worst = max(worst, abs(e - e_p), abs(n - n_p))
    print(f"{'ok' if worst <= VALIDATE_TOL_MPS else 'FAIL'} vs primer table, worst {worst:.1f} m/s")

    header = "alt_msl_m,east_mps,north_mps,east_width_mps,north_width_mps"
    table = np.column_stack([grid, east, north, east_w, north_w])
    np.savetxt(HERE / "balloon_winds_ops_p6.csv", table, delimiter=",", header=header, comments="",
               fmt=["%.0f", "%.2f", "%.2f", "%.2f", "%.2f"])
    print("wrote balloon_winds_ops_p6.csv")
    gram = {a: digitize_gram(plots[a], a) for a in IMAGE_INDEX}
    lo = max(gram[a]["h_m"].min() for a in gram)
    hi = min(gram[a]["h_m"].max() for a in gram)
    g_grid = np.arange(np.ceil(lo / GRID_STEP_M) * GRID_STEP_M, hi + 1e-9, GRID_STEP_M)
    g_cols = [np.interp(g_grid, gram[a]["h_m"], gram[a][key]) for key in ("wind", "unc") for a in IMAGE_INDEX]
    header = "alt_msl_m,east_mps,north_mps,east_unc_mps,north_unc_mps"
    np.savetxt(HERE / "gram_nominal_winds.csv", np.column_stack([g_grid, *g_cols]), delimiter=",",
               header=header, comments="", fmt=["%.0f", "%.2f", "%.2f", "%.2f", "%.2f"])
    print("wrote gram_nominal_winds.csv")
    spread = {a: gram_wind_spread(plots[a], a, gram[a]) for a in IMAGE_INDEX}
    s_cols = []
    for key in ("sigma", "mid"):
        for a in IMAGE_INDEX:
            h_m = px_to_km(np.arange(len(spread[a][key]))) * 1000.0  # every row's height, descending
            s_cols.append(np.interp(g_grid, h_m[::-1], spread[a][key][::-1]))
    header = "alt_msl_m,sigma_east_mps,sigma_north_mps,mid_east_mps,mid_north_mps"
    np.savetxt(HERE / "gram_wind_sigma.csv", np.column_stack([g_grid, *s_cols]), delimiter=",",
               header=header, comments="", fmt=["%.0f", "%.2f", "%.2f", "%.2f", "%.2f"])
    print("wrote gram_wind_sigma.csv")
    density_rgb = load_density_plot(pdf)
    if not check_density_calibration(density_rgb):
        raise RuntimeError("density calibration off, wrong image?")
    dens = gram_density_spread(density_rgb)
    d_grid = np.arange(0.0, 80_000.0 + 1e-9, DENSITY_GRID_STEP_M)
    h_m = density_px_to_km(np.arange(len(dens["sigma"]))) * 1000.0
    d_cols = [np.interp(d_grid, h_m[::-1], dens[key][::-1]) for key in ("sigma", "mid")]
    header = "alt_m,sigma_frac,mid_ratio"
    np.savetxt(HERE / "gram_density_sigma.csv", np.column_stack([d_grid, *d_cols]), delimiter=",",
               header=header, comments="", fmt=["%.0f", "%.4f", "%.4f"])
    print("wrote gram_density_sigma.csv")

    w, h = IMAGE_SIZE
    overlay = Image.new("RGB", (3 * w, h), "white")

    def draw_bounds(draw, bounds):
        top, bottom = bounds["coverage"]
        for y in range(top, bottom + 1):
            for x in (bounds["left"][y], bounds["right"][y]):
                draw.point([(x - 1, y), (x, y), (x + 1, y)], fill=(255, 140, 0))

    for k, axis in enumerate(IMAGE_INDEX):
        img = Image.fromarray(plots[axis].astype(np.uint8))
        draw = ImageDraw.Draw(img)
        rows, centres = traced[axis][3]
        for y, x in zip(rows, centres):
            draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(0, 200, 0))
        for (rows, cols), colour in [(gram[axis]["traced_px"], (0, 220, 255)), (gram[axis]["envelope_px"], (255, 0, 255))]:
            for y, x in zip(rows, cols):
                draw.point([(x - 1, y), (x, y), (x + 1, y)], fill=colour)
        draw_bounds(draw, spread[axis])
        overlay.paste(img, (k * w, 0))
    img = Image.fromarray(density_rgb.astype(np.uint8))
    draw_bounds(ImageDraw.Draw(img), dens)
    overlay.paste(img, (2 * w, 0))
    overlay.save(HERE / "balloon_overlay.png")
    print("wrote balloon_overlay.png")


if __name__ == "__main__":
    main()
