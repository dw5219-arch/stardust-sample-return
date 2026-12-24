"""aero tables and curves from Mitcheltree et al., AIAA 97-2304 (NTRS 20040105538)"""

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

# typed in: source, alt_km, mach, alpha_deg, ca, cn, cm_nose
TABLES = [
    # table 2
    ("table2_dsmc_ref4", 100.9, "", 0, 1.86303, 0.0, 0.0),
    ("table2_dsmc_ref4", 100.9, "", 10, 1.80815, 0.219899, -0.07736),
    ("table2_dsmc_ref4", 83.7, "", 0, 1.60761, 0.0, 0.0),
    ("table2_dsmc_ref4", 83.7, "", 10, 1.52884, 0.138041, -0.03952),
    # table 3
    ("table3_dsmc_ref5", 134.7, "", 0, 2.039, 0.0, 0.0),
    ("table3_dsmc_ref5", 134.7, "", 10, 1.961, 0.3294, -0.0875),
    ("table3_dsmc_ref5", 134.7, "", 30, 1.541, 0.8432, -0.2234),
    ("table3_dsmc_ref5", 100.9, "", 0, 1.831, 0.0, 0.0),
    ("table3_dsmc_ref5", 100.9, "", 10, 1.772, 0.2330, -0.0738),
    ("table3_dsmc_ref5", 100.9, "", 30, 1.403, 0.5896, -0.2050),
    ("table3_dsmc_ref5", 83.7, "", 0, 1.553, 0.0, 0.0),
    ("table3_dsmc_ref5", 83.7, "", 10, 1.479, 0.1244, -0.0505),
    ("table3_dsmc_ref5", 83.7, "", 30, 1.097, 0.3299, -0.1671),
    # table 5
    ("table5_laura", "", 42.7, 10, 1.4807, 0.10903, -0.05483),
    ("table5_laura", "", 40.5, 10, 1.4455, 0.08874, -0.06308),
    ("table5_laura", "", 35.4, 5, 1.4740, 0.04476, -0.03206),
    ("table5_laura", "", 35.4, 10, 1.4338, 0.08650, -0.06136),
    ("table5_laura", "", 24.7, 5, 1.4708, 0.04342, -0.03176),
    ("table5_laura", "", 24.7, 10, 1.4303, 0.08330, -0.05996),
    ("table5_laura", "", 17.1, 5, 1.4806, 0.04451, -0.03224),
    ("table5_laura", "", 17.1, 10, 1.4208, 0.07461, -0.05223),
    ("table5_laura", "", 12.2, 5, 1.4889, 0.04452, -0.03220),
    ("table5_laura", "", 12.2, 10, 1.4242, 0.07508, -0.05172),
    ("table5_laura", "", 10.5, 5, 1.498, 0.04074, -0.02822),
    ("table5_laura", "", 8.5, 5, 1.496, 0.03036, -0.01895),
    ("table5_laura", "", 7.15, 5, 1.477, 0.02270, -0.01309),
]


def page_image(reader: PdfReader, page: int) -> Image.Image:
    """page scan, greyscale"""
    return Image.open(io.BytesIO(reader.pages[page - 1].images[0].data)).convert("L")


def groups(idx) -> list[float]:
    """centres of runs of consecutive indices"""
    out, cur = [], [idx[0]]
    for i in idx[1:]:
        if i == cur[-1] + 1:
            cur.append(i)
        else:
            out.append(float(np.mean(cur)))
            cur = [i]
    out.append(float(np.mean(cur)))
    return out


def track(dark: np.ndarray, col0: int, row0: float, col_end: int, win: float, half: float,
          lookback: int) -> dict[int, float]:
    """follow a curve column by column"""
    step = 1 if col_end > col0 else -1
    found = {col0: row0}
    hist = [(col0, row0)]
    for col in range(col0 + step, col_end, step):
        if len(hist) > lookback:
            (ca, ra), (cb, rb) = hist[-lookback - 1], hist[-1]
            pred = rb + (rb - ra) / (cb - ca) * (col - cb)
        else:
            pred = hist[-1][1]
        lo, hi = int(pred - win), int(pred + win) + 1
        rows = lo + np.flatnonzero(dark[lo:hi, col])
        if len(rows):
            r0 = rows[np.argmin(np.abs(rows - pred))]
            y = float(rows[np.abs(rows - r0) <= half].mean())
            found[col] = y
            hist.append((col, y))
    return found


def both_ways(dark, col0, row0, lo_col, hi_col, **kw) -> tuple[np.ndarray, np.ndarray]:
    """track both ways from a start point"""
    pts = track(dark, col0, row0, lo_col, **kw)
    pts.update(track(dark, col0, row0, hi_col, **kw))
    cols = np.array(sorted(pts))
    return cols, np.array([pts[c] for c in cols])


# fig 7 (p. 9): cm about 0.36 D, four Kn
def fig7(reader: PdfReader, overlay: list) -> np.ndarray:
    img = page_image(reader, 9).crop((300, 220, 1250, 920))
    dark = np.asarray(img) < 140
    fx = np.polyfit([210.5, 292.5, 374.5, 456.5, 538.5, 619.5, 701.5, 783.5, 864.5],
                    np.arange(10, 91, 10), 1)
    tick_rows = [87.5, 219.5, 350.0, 480.5, 609.0]
    tick_vals = [0.10, 0.05, 0.0, -0.05, -0.10]
    fy, gy = np.polyfit(tick_rows, tick_vals, 1), np.polyfit(tick_vals, tick_rows, 1)
    col_of = lambda a: int(round((a - fx[1]) / fx[0]))
    grid = np.arange(0, 91, 1.0)
    curves = {}
    for name, v0 in (("fm", 0.0162), ("kn0136", 0.0020), ("kn003", -0.0062), ("cont", -0.0164)):
        cols, rows = both_ways(dark, col_of(5), float(np.polyval(gy, v0)), col_of(1), col_of(89.9) + 1,
                               win=5, half=2, lookback=7)
        curves[name] = np.interp(grid, np.polyval(fx, cols), np.polyval(fy, rows))
        curves[name][0] = 0.0
    lo_r, hi_r = int(np.polyval(gy, 0.026)), int(np.polyval(gy, -0.013))
    tail = {}
    for col in range(col_of(81.5), col_of(90) + 1):
        idx = np.flatnonzero(dark[lo_r:hi_r, col])
        if len(idx) == 0:
            continue
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        vals = sorted((float(np.polyval(fy, r.mean() + lo_r)) for r in runs), reverse=True)
        if len(vals) == 4:
            tail[float(np.polyval(fx, col))] = vals
    ta = np.array(sorted(tail))
    tv = np.array([tail[a] for a in ta])
    first = ta[0]
    for j, name in enumerate(("cont", "kn003", "kn0136", "fm")):
        late = grid > 81
        sep = grid >= first
        curves[name][sep] = np.interp(grid[sep], ta, tv[:, j])
        gap = late & ~sep
        curves[name][gap] = np.interp(grid[gap], [81, ta[0]], [curves[name][81], tv[0, j]])
    rgb = img.convert("RGB")
    draw = ImageDraw.Draw(rgb)
    for name, colour in (("fm", "red"), ("kn0136", "green"), ("kn003", "blue"), ("cont", "magenta")):
        for a, v in zip(grid, curves[name]):
            x, y = (a - fx[1]) / fx[0], np.polyval(gy, v)
            draw.ellipse([x - 3, y - 3, x + 3, y + 3], outline=colour)
    overlay.append(("Fig. 7", rgb))
    return np.column_stack([grid] + [curves[k] for k in ("fm", "kn0136", "kn003", "cont")])


# fig 2 (p. 8): free molecular, alpha 0-180
def fig2(reader: PdfReader, overlay: list) -> np.ndarray:
    img = page_image(reader, 8).crop((300, 1200, 1210, 1880)).rotate(0.7, resample=Image.BICUBIC,
                                                                      fillcolor=255)
    dark = np.asarray(img) < 128
    cols = np.arange(110, 880, 4)
    rows = [575 + np.median(np.flatnonzero(dark[575:600, c])) if dark[575:600, c].any() else np.nan
            for c in cols]
    rows = np.array(rows)
    ok = ~np.isnan(rows)
    bottom = np.polyfit(cols[ok], rows[ok], 1)
    rr = np.arange(60, 570, 4)
    cc = np.array([85 + np.median(np.flatnonzero(dark[r, 85:105])) if dark[r, 85:105].any() else np.nan
                   for r in rr])
    ok = ~np.isnan(cc)
    left = np.polyfit(rr[ok], cc[ok], 1)
    tick_cols = [c for c in range(100, 890)
                 if dark[int(np.polyval(bottom, c) - 12):int(np.polyval(bottom, c) - 4), c].sum() >= 5]
    tick_rows = [r for r in range(40, 600)
                 if dark[r, int(np.polyval(left, r) + 4):int(np.polyval(left, r) + 12)].sum() >= 5]
    bt = groups(tick_cols)
    lt = [r for r in groups(tick_rows) if 88 < r < 578]
    fa = np.polyfit(bt, [50, 100, 150], 1)
    fv = np.polyfit(lt, [2, 1, 0, -1, -2], 1)

    def to_val(c, r):
        cb = (c + left[0] * (bottom[1] - r)) / (1 - left[0] * bottom[0])
        rl = (r + bottom[0] * (left[1] - c)) / (1 - bottom[0] * left[0])
        return np.polyval(fa, cb), np.polyval(fv, rl)

    def to_px(a, v):
        c, r = (a - fa[1]) / fa[0], (v - fv[1]) / fv[0]
        for _ in range(5):
            a1, v1 = to_val(c, r)
            c, r = c + (a - a1) / fa[0], r + (v - v1) / fv[0]
        return c, r

    grid = np.arange(0, 181, 2.0)

    def trace(a0, v0, win):
        c0, r0 = to_px(a0, v0)
        cs, rs = both_ways(dark, int(round(c0)), r0, 100, 860, win=win, half=2, lookback=9)
        a, v = to_val(cs, rs)
        o = np.argsort(a)
        return np.interp(grid, a[o], v[o])

    ca = trace(4, 2.05, 4)
    cn = trace(10, 0.33, 5)
    cm_left, cm_right = trace(10, -0.08, 5), trace(176, -0.11, 5)
    cm = np.where(grid >= 106, cm_right, cm_left)
    small = grid < 10
    cn[small] = np.interp(grid[small], [0, 10], [0, float(cn[grid == 10][0])])
    cm[small] = np.interp(grid[small], [0, 10], [0, float(cm[grid == 10][0])])
    cn[0] = cm[0] = cn[-1] = cm[-1] = 0.0
    rgb = img.convert("RGB")
    draw = ImageDraw.Draw(rgb)
    for arr, colour in ((ca, "red"), (cn, "blue"), (cm, "green")):
        for a, v in zip(grid, arr):
            x, y = to_px(a, v)
            draw.ellipse([x - 3, y - 3, x + 3, y + 3], outline=colour)
    overlay.append(("Fig. 2", rgb))
    return np.column_stack([grid, ca, cn, cm])


# figs 16-17 (p. 10): alpha 5 by mach
def fig16_17(reader: PdfReader, overlay: list) -> np.ndarray:
    page = page_image(reader, 10)
    out = {}
    specs = {
        # box, x ticks, y ticks, start point
        "cn": ((1330, 230, 2230, 880), ([263.5, 410.5, 557.5, 704.5, 851.5], [2, 4, 6, 8, 10]),
               ([48.5, 135, 221, 306.5, 392.5, 479.5, 568], [0.06, 0.05, 0.04, 0.03, 0.02, 0.01, 0.0]),
               (8.5, 0.0304)),
        "cm": ((1330, 1230, 2230, 1880), ([260.5, 407.5, 554.5], [2, 4, 6]),
               ([48.5, 180.5, 309.5, 439, 568], [0.0, -0.01, -0.02, -0.03, -0.04]),
               (8.5, -0.0190)),
    }
    grid = np.round(np.arange(1.3, 7.11, 0.1), 2)
    for name, (box, xt, yt, start) in specs.items():
        img = page.crop(box)
        dark = np.asarray(img) < 128
        fx, gx = np.polyfit(xt[0], xt[1], 1), np.polyfit(xt[1], xt[0], 1)
        fy, gy = np.polyfit(yt[0], yt[1], 1), np.polyfit(yt[1], yt[0], 1)
        c0 = int(round(np.polyval(gx, start[0])))
        cols, rows = both_ways(dark, c0, float(np.polyval(gy, start[1])), int(np.polyval(gx, 0.9)),
                               int(np.polyval(gx, 10.0)), win=6, half=1, lookback=5)
        out[name] = np.interp(grid, np.polyval(fx, cols), np.polyval(fy, rows))
        rgb = img.convert("RGB")
        draw = ImageDraw.Draw(rgb)
        for m, v in zip(grid, out[name]):
            x, y = np.polyval(gx, m), np.polyval(gy, v)
            draw.ellipse([x - 2, y - 2, x + 2, y + 2], outline="red")
        overlay.append(("Fig. 16" if name == "cn" else "Fig. 17", rgb))
    rows = [(m, cn, cm, "fig16_17_database") for m, cn, cm in zip(grid, out["cn"], out["cm"])]
    for src, _, mach, alpha, _, cn, cm in TABLES:
        if src == "table5_laura" and alpha == 5:
            rows.append((mach, cn, cm, "table5_laura"))
    rows.sort(key=lambda r: r[0])
    return rows


def save_overlay(panels: list) -> None:
    width = max(im.width for _, im in panels)
    height = sum(im.height + 30 for _, im in panels)
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    y = 0
    for title, im in panels:
        draw.text((10, y + 8), title, fill="black")
        sheet.paste(im, (0, y + 30))
        y += im.height + 30
    sheet.save(HERE / "aero_overlay.png")


def main() -> None:
    if len(sys.argv) > 1:
        pdf = Path(sys.argv[1])
    else:
        pdf = Path(tempfile.gettempdir()) / "stardust_aero_20040105538.pdf"
        if not pdf.exists():
            urllib.request.urlretrieve(URL, pdf)
    reader = PdfReader(pdf)
    panels: list = []
    with open(HERE / "aero_tables.csv", "w") as f:
        f.write("source,alt_km,mach,alpha_deg,ca,cn,cm_nose\n")
        for row in TABLES:
            f.write(",".join(str(x) for x in row) + "\n")

    fm = fig2(reader, panels)
    with open(HERE / "aero_free_molecular.csv", "w") as f:
        f.write("alpha_deg,ca,cn,cm_nose\n")
        for r in fm:
            f.write(f"{r[0]:.0f},{r[1]:.4f},{r[2]:.4f},{r[3]:.4f}\n")

    m7 = fig7(reader, panels)
    with open(HERE / "aero_moment_cg036.csv", "w") as f:
        f.write("alpha_deg,cm_fm,cm_kn0136,cm_kn003,cm_cont\n")
        for r in m7:
            f.write(f"{r[0]:.0f},{r[1]:.4f},{r[2]:.4f},{r[3]:.4f},{r[4]:.4f}\n")

    a5 = fig16_17(reader, panels)
    with open(HERE / "aero_alpha5_mach.csv", "w") as f:
        f.write("mach,cn,cm_nose,source\n")
        for m, cn, cm, src in a5:
            f.write(f"{m:g},{cn:.5f},{cm:.5f},{src}\n")

    save_overlay(panels)
    print("wrote aero csvs + aero_overlay.png")


if __name__ == "__main__":
    main()
