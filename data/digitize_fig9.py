"""digitize Fig. 9 of the BET paper (radar track on the chutes), slides NTRS 20080013470 p. 13

    uv run --with pypdf python -m data.digitize_fig9 [slides.pdf]
"""

import io
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pypdf import PdfReader
from scipy import ndimage, signal

from stardust_sim.check import REAL_LAT_DEG, REAL_LON_DEG, east_north_km

URL = "https://ntrs.nasa.gov/api/citations/20080013470/downloads/20080013470.pdf"
HERE = Path(__file__).resolve().parent
PAGE, IMAGE = 13, 2
LAT0, LON0 = 40.31, 246.25  # axis origin, the plot uses east longitude

# tick positions read off the figure (px)
LON_AXIS = (1.77480, 141.77)  # v = a u + b
LAT_AXIS = (-0.05549, 759.39)
LAT_TICK_COLS = [340.5, 453.5, 566.5, 679.5, 793.0, 905.5, 1018.5, 1132.0]  # 40.31 to 40.38
LON_TICK_ROWS = [491.5, 541.5, 591.5, 641.5, 691.5, 741.5]  # 246.25 to 246.50
ALT_GRID_ROWS = [490.0, 427.5, 364.5, 302.0, 239.0, 176.0, 113.0, 50.5]  # 0 to 35 km at u = 197

DROGUE_FOOT = (606, 510.0)  # bottom of the top marker's drop line


def load_figure(pdf_path: Path) -> np.ndarray:
    page = PdfReader(pdf_path).pages[PAGE - 1]
    return np.asarray(Image.open(io.BytesIO(page.images[IMAGE].data)).convert("RGB")).astype(int)


def calibrate():
    """fit u, v = c0 + c1 dlat + c2 dlon + c3 alt through the ticks"""
    a1, b1 = LON_AXIS
    a2, b2 = LAT_AXIS
    pts = []
    for k, c in enumerate(LAT_TICK_COLS):
        u = c - 8 / a1  # tick marks sit 8 px off the axis
        pts.append((0.01 * k, 0.25, 0.0, u, a2 * u + b2))
    for k, row in enumerate(LON_TICK_ROWS):
        v = row - 9 * a2
        pts.append((0.0, 0.05 * k, 0.0, (v - b1) / a1, v))
    for k, row in enumerate(ALT_GRID_ROWS):
        pts.append((0.0, 0.0, 5.0 * k, 197.0, row))
    P = np.array(pts)
    X = np.column_stack([np.ones(len(P)), P[:, :3]])
    cu = np.linalg.lstsq(X, P[:, 3], rcond=None)[0]
    cv = np.linalg.lstsq(X, P[:, 4], rcond=None)[0]
    worst = max(np.abs(P[:, 3] - X @ cu).max(), np.abs(P[:, 4] - X @ cv).max())
    return cu, cv, worst


def runs(col):
    idx = np.flatnonzero(col)
    if len(idx) == 0:
        return []
    out, s = [], idx[0]
    for i, j in zip(idx[:-1], idx[1:]):
        if j != i + 1:
            out.append((s, i))
            s = j
    out.append((s, idx[-1]))
    return out


def find_markers(redness):
    """hollow red circles, chained from the top one down"""
    yy, xx = np.mgrid[-10:11, -10:11]
    rad = np.hypot(xx, yy)
    ring = ((rad > 5.5) & (rad < 7.5)).astype(float)
    inner = (rad < 4.0).astype(float)
    kernel = ring / ring.sum() - 0.5 * inner / inner.sum()
    score = signal.fftconvolve(redness, kernel[::-1, ::-1], mode="same")
    peaks = (score == ndimage.maximum_filter(score, size=5)) & (score > 0.42)
    vs, us = np.nonzero(peaks)
    left = list(zip(us.astype(float), vs.astype(float)))
    chain = [left.pop(int(np.argmin(vs)))]
    while left:
        d = [np.hypot(u - chain[-1][0], v - chain[-1][1]) for u, v in left]
        k = int(np.argmin(d))
        if d[k] > 80:
            break
        chain.append(left.pop(k))
    return np.array(chain)


def trace_diagonal(blue):
    """the drop lines' floor for the upper leg, followed column by column to the corner"""
    us, vs = [DROGUE_FOOT[0]], [DROGUE_FOOT[1]]
    for u in range(DROGUE_FOOT[0] - 1, 384, -1):
        pred = np.polyval(np.polyfit(us[-12:], vs[-12:], 1), u) if len(us) >= 6 else vs[-1] + 0.66
        near = [(a, z) for a, z in runs(blue[:, u]) if a - 3 <= pred <= z + 3]
        if not near:
            continue
        a, z = min(near, key=lambda r: abs((r[0] + r[1]) / 2 - pred))
        us.append(u)
        vs.append((a + z) / 2 if z - a <= 3 else pred)  # a drop line crosses, keep the guess
    return np.array(us[::-1]), np.array(vs[::-1])


def main() -> None:
    if len(sys.argv) > 1:
        pdf = Path(sys.argv[1])
    else:
        pdf = Path(tempfile.mkdtemp()) / "20080013470.pdf"
        print("downloading " + URL)
        urllib.request.urlretrieve(URL, pdf)
    img = load_figure(pdf)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    blue = (b > 150) & (r < 150) & (g < 150) & (b - r > 60)
    red = (r > 170) & (g < 120) & (b < 120)
    redness = np.clip((r - 0.5 * (g + b)) / 255.0, 0, 1)

    cu, cv, worst = calibrate()
    A = np.array([[cu[1], cu[2]], [cv[1], cv[2]]])

    def invert(u, v_top, v_foot):
        dlat, dlon = np.linalg.solve(A, [u - cu[0], v_foot - cv[0]])
        return LAT0 + dlat, LON0 + dlon, (v_top - v_foot) / cv[3]

    def floor(u):
        idx = np.flatnonzero(blue[560:720, int(round(u))])
        return 560 + idx.max() if len(idx) else np.nan

    def red_top(u):
        idx = np.flatnonzero(red[540:720, u])
        return 540 + idx.min() if len(idx) else np.nan

    # separate markers: drop line foot on the diagonal until the turn, then on the floor
    chain = find_markers(redness)
    diag_u, diag_v = trace_diagonal(blue)
    turn = int(np.argmin(chain[:20, 0]))
    rows = []
    for i, (u, v) in enumerate(chain):
        foot = np.interp(u, diag_u, diag_v) if i <= turn else floor(u)
        rows.append(("marker", i, u, v) + invert(u, v, foot))

    # below that the rings overlap: follow the top of the red band, center is one radius under it
    # (radius times sqrt(1 + slope^2) for a dense row of rings on a slope)
    ring_r = []
    for u, v in chain[-7:]:
        k = np.argmin(abs(chain[:, 0] - u))
        s = (chain[k, 1] - chain[k - 1, 1]) / (chain[k, 0] - chain[k - 1, 0])
        ring_r.append((v - red_top(int(u))) / np.sqrt(1 + s**2))
    ring_r = float(np.mean(ring_r))
    end = max(u for u in range(700, 1000) if not np.isnan(red_top(u)))
    us = np.arange(690, end + 1)
    top = np.convolve([red_top(u) for u in us], np.ones(9) / 9, mode="same")
    slope = np.gradient(top)
    center = top + ring_r * np.sqrt(1 + slope**2)
    first = int(chain[-1, 0]) + 3
    for u in list(range(first, end - 7, 3)) + [end - 7]:
        k = u - us[0]
        rows.append(("curve", len(rows), float(u), center[k]) + invert(u, center[k], floor(u)))

    out = HERE / "bet_fig9_track.csv"
    with open(out, "w") as f:
        f.write("kind,index,lat_deg,lon_deg,alt_msl_km\n")
        for kind, i, u, v, lat, lon, alt in rows:
            f.write("%s,%d,%.5f,%.5f,%.3f\n" % (kind, i, lat, lon - 360.0, alt))
    print("wrote %s: %d markers, %d curve points" % (out.name, len(chain), len(rows) - len(chain)))

    im = Image.fromarray(img.astype(np.uint8))
    draw = ImageDraw.Draw(im)
    for kind, i, u, v, *_ in rows:
        draw.ellipse((u - 2, v - 2, u + 2, v + 2), fill=(0, 190, 0) if kind == "marker" else (255, 140, 0))
    for u, v in zip(diag_u[::4], diag_v[::4]):
        draw.point((u, v), fill=(0, 0, 0))
    im.save(HERE / "fig9_overlay.png")

    alts = [row[6] for row in rows]
    print("top marker %.2f km, turn at marker %d (%.2f km), last separate marker %.2f km, track ends %.2f km"
          % (alts[0], turn, alts[turn], alts[len(chain) - 1], alts[-1]))

    def tag(ok):
        return "ok" if ok else "FAIL"

    print("check a %s: calibration fits every tick within %.2f px" % (tag(worst < 2.0), worst))
    seam = []
    for u, v in chain[-4:]:
        k = int(round(u)) - us[0]
        seam.append(invert(u, center[k], floor(u))[2] - invert(u, v, floor(u))[2])
    seam = max(abs(np.array(seam)))
    print("check b %s: curve and markers agree within %.3f km where both exist" % (tag(seam < 0.1), seam))
    e, n = east_north_km(rows[-1][4], rows[-1][5] - 360.0, REAL_LAT_DEG, REAL_LON_DEG)
    miss = float(np.hypot(e, n))
    print("check c %s: track ends %.2f km from the real landing" % (tag(miss < 0.5), miss))


if __name__ == "__main__":
    main()
