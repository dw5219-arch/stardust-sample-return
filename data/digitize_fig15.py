"""Digitize Fig. 15 (axial-force coefficient C_A vs. Mach, alpha = 5 deg) of the Stardust aero paper.

Paper: Mitcheltree, Wilmoth, Cheatwood, Brauckmann, Greene, "Aerodynamics of Stardust Sample
Return Capsule", NASA Langley / AIAA 1997, NTRS 20040105538. Fig. 15 is on page 10.

    uv run --with pypdf --with pillow python data/digitize_fig15.py            # downloads the paper
    uv run --with pypdf --with pillow python data/digitize_fig15.py paper.pdf  # or use a local copy

Writes, next to this script:
    fig15_ca_vs_mach.csv   every traced point of the "Database" line (mach, ca)
    fig15_overlay.png      the figure with the traced points drawn on it, to check the trace by eye

"""

import io
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pypdf import PdfReader

URL = "https://ntrs.nasa.gov/api/citations/20040105538/downloads/20040105538.pdf"
HERE = Path(__file__).resolve().parent
PAGE = 10
CROP = (280, 2230, 1160, 2880)  
AXIS_COL, AXIS_ROW = 107, 574 


def load_figure(pdf_path: Path) -> Image.Image:
    page = PdfReader(pdf_path).pages[PAGE - 1]
    scan = Image.open(io.BytesIO(page.images[0].data)).convert("L")
    return scan.crop(CROP)


def groups(idx) -> list[float]:
    """Centers of runs of consecutive indices."""
    out, cur = [], [idx[0]]
    for i in idx[1:]:
        if i == cur[-1] + 1:
            cur.append(i)
        else:
            out.append(float(np.mean(cur)))
            cur = [i]
    out.append(float(np.mean(cur)))
    return out


def calibrate(dark: np.ndarray):
    """Fit pixel -> value lines through the major tick marks on each axis."""
    xa, yb = AXIS_COL, AXIS_ROW
    bottom = [c for c in groups(np.flatnonzero(dark[yb - 12 : yb - 2, :].sum(0) >= 5)) if c > 100]
    bottom = [c for c in bottom if min(abs(c - (105.5 + 73.75 * m)) for m in range(0, 11, 2)) < 6]
    mach = np.array([round((c - 105.5) / 73.75) for c in bottom], float)
    left = groups(np.flatnonzero(dark[:, xa + 3 : xa + 13].sum(1) >= 8))
    left = [c for c in left if min(abs(c - (56 + 64.25 * k)) for k in range(9)) < 4]
    ca = np.array([round(1.6 - 0.1 * round((c - 56) / 64.25), 1) for c in left])
    fx, fy = np.polyfit(bottom, mach, 1), np.polyfit(left, ca, 1)
    rx = np.abs(mach - np.polyval(fx, bottom)).max()
    ry = np.abs(ca - np.polyval(fy, left)).max()
    print(f"Mach axis: {1 / fx[0]:.2f} px per Mach, {len(bottom)} ticks, max residual {rx:.4f} Mach")
    print(f"C_A axis:  {0.1 / abs(fy[0]):.2f} px per 0.1, {len(left)} ticks, max residual {ry:.4f}")
    return fx, fy, rx, ry


def runs(v):
    idx = np.flatnonzero(v)
    if len(idx) == 0:
        return []
    out, s = [], idx[0]
    for i, j in zip(idx[:-1], idx[1:]):
        if j != i + 1:
            out.append((s, i))
            s = j
    out.append((s, idx[-1]))
    return out


def trace(mask, scan, start, stop, seed, max_run=6, tol=5, max_gap=40):
    """Follow the line. scan='col': for each column find the line's row; 'row': the reverse."""
    step = 1 if stop > start else -1
    pts, gap = [], 0
    for k in range(start, stop, step):
        rs = runs(mask[:, k] if scan == "col" else mask[k, :])
        if len(pts) >= 8:
            last = np.array(pts[-25:])
            pred = np.polyval(np.polyfit(last[:, 0], last[:, 1], 1), k)
        else:
            pred = pts[-1][1] if pts else seed
        near = [
            r for r in rs
            if abs((r[0] + r[1]) / 2 - pred) <= tol + gap * 0.15 and r[1] - r[0] <= max_run
        ]
        if not near:
            gap += 1  
            if gap > max_gap:
                break
            continue
        r = min(near, key=lambda r: abs((r[0] + r[1]) / 2 - pred))
        pts.append((k, (r[0] + r[1]) / 2))
        gap = 0
    return pts


def main() -> None:
    if len(sys.argv) > 1:
        pdf = Path(sys.argv[1])
    else:
        pdf = Path(tempfile.mkdtemp()) / "20040105538.pdf"
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, pdf)
    fig = load_figure(pdf)
    dark = np.array(fig) < 128

    fx, fy, rx, ry = calibrate(dark)
    to_mach = lambda c: np.polyval(fx, c)
    to_ca = lambda r: np.polyval(fy, r)
    col_of = lambda m: (m - fx[1]) / fx[0]
    row_of = lambda c: (c - fy[1]) / fy[0]

    mask = dark.copy()  # hide everything that isn't the curve
    mask[:, : AXIS_COL + 4] = False
    mask[AXIS_ROW - 3 :, :] = False
    mask[265:495, 325:700] = False  # legend
    mask[35:110, 295:610] = False  # title

    a = trace(mask, "col", int(col_of(10.0)) - 2, int(col_of(1.55)), seed=row_of(1.48))
    b = trace(mask, "row", int(round(a[-1][1])) + 1, int(row_of(0.90)), seed=a[-1][0], max_run=7, tol=4)
    c = trace(mask, "col", int(round(b[-1][1])) - 1, int(col_of(0.10)), seed=b[-1][0], max_run=7, tol=4)
    pts = [(x, y) for x, y in a] + [(x, y) for y, x in b] + [(x, y) for x, y in c]
    curve = np.array(sorted((to_mach(x), to_ca(y)) for x, y in pts))
    np.savetxt(HERE / "fig15_ca_vs_mach.csv", curve, delimiter=",", header="mach,ca", comments="", fmt="%.4f")
    print(f"traced {len(curve)} points, Mach {curve[0, 0]:.2f} to {curve[-1, 0]:.2f}")

    overlay = fig.convert("RGB")
    draw = ImageDraw.Draw(overlay)
    for (x, y), colour in [(p, (255, 0, 0)) for p in a] + [((x, y), (0, 140, 255)) for y, x in b] + [
        (p, (0, 190, 0)) for p in c
    ]:
        draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=colour)
    overlay.save(HERE / "fig15_overlay.png")

    m, ca = curve[:, 0], curve[:, 1]
    dm = np.hypot(abs(fx[0]), rx)  
    dc = np.hypot(abs(fy[0]), ry)  
    print(f"\n{'Mach':>6} {'C_A':>6} {'+-':>6}")
    for x in [0.16, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.4,
              1.6, 1.8, 2.0, 2.2, 2.5, 3.0, 3.5, 4.0, 5.0, 7.0, 8.5, 10.0]:
        slope = (np.interp(x + 0.05, m, ca) - np.interp(x - 0.05, m, ca)) / 0.10
        print(f"{x:6.2f} {np.interp(x, m, ca):6.3f} {np.hypot(dc, abs(slope) * dm):6.3f}")


if __name__ == "__main__":
    main()
