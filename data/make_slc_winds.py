"""winds that actually blew: Salt Lake City balloon, 12 UTC Jan 15 2006 (~2 h after landing, ~130 km east)

    uv run --with certifi python -m data.make_slc_winds [sounding.html]

University of Wyoming sounding archive, station 72572. The sounding gives where the wind comes FROM,
the sim wants where it blows TOWARD, and heights are geopotential, the sim's are geometric.
"""

import math
import re
import ssl
import sys
import urllib.request
from pathlib import Path

import numpy as np

URL = ("https://weather.uwyo.edu/wsgi/sounding?datetime=2006-01-15%2012:00:00"
       "&id=72572&type=TEXT:LIST&src=UNKNOWN")
HERE = Path(__file__).resolve().parent
OUT = HERE / "slc_winds_2006-01-15_12z.csv"
R_EARTH_M = 6356766.0  # geopotential -> geometric, same radius as atmosphere.py


def rows(html: str) -> list[tuple[float, float, float]]:
    """(geometric height m, toward east, toward north) for every level with a wind"""
    text = re.sub(r"<[^>]*>", "", html)
    out = []
    for line in text.splitlines():
        p = line.split()  # PRES HGHT TEMP DWPT RELH MIXR DRCT SPED THTA THTE THTV
        if len(p) != 11 or not all(re.fullmatch(r"-?\d+(\.\d+)?", x) for x in p):
            continue  # header, or a level with a missing field
        gz, from_deg, speed = float(p[1]), math.radians(float(p[6])), float(p[7])
        out.append((R_EARTH_M * gz / (R_EARTH_M - gz), -speed * math.sin(from_deg), -speed * math.cos(from_deg)))
    return out


def main() -> None:
    if len(sys.argv) > 1:
        html = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
    else:
        try:
            import certifi  # uv's python doesn't see the system certificates
            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = None
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60, context=ctx) as r:
            html = r.read().decode("utf-8", errors="replace")
    table = np.array(sorted(rows(html)))
    table = table[np.r_[True, np.diff(table[:, 0]) > 0]]  # interp needs heights strictly rising
    if len(table) < 100 or table[-1, 0] < 30e3 or table[0, 0] > 1400:
        raise SystemExit(f"sounding looks incomplete: {len(table)} levels, {table[0, 0]:.0f}-{table[-1, 0]:.0f} m")
    np.savetxt(OUT, table, delimiter=",", header="alt_msl_m,east_mps,north_mps", comments="",
               fmt=["%.0f", "%.2f", "%.2f"])
    print("wrote", OUT.name, len(table), "levels,", round(table[0, 0]), "to", round(table[-1, 0]), "m")


if __name__ == "__main__":
    main()
