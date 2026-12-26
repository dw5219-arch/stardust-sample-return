"""predicted capsule track from the stardust SPK"""

import hashlib
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import spiceypy as spice
from spiceypy.utils.exceptions import SpiceyError

HERE = Path(__file__).resolve().parent
OUT = HERE / "spk_track.csv"

KERNELS = {  # name: (url, sha256)
    "naif0012.tls": (
        "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/lsk/naif0012.tls",
        "678e32bdb5a744117a467cd9601cd6b373f0e9bc9bbde1371d5eee39600a039b",
    ),
    "earth_620120_260806.bpc": (
        "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/earth_620120_260806.bpc",
        "652b02c0b3a5a283d393497f7f96e1fe4aa47ee6dcc035a089eb9e6b5df86643",
    ),
    "sdu_s_src.bsp": (
        "https://naif.jpl.nasa.gov/pub/naif/pds/data/sdu-c-spice-6-v1.0/sdsp_1000/data/spk/sdu_s_src.bsp",
        "5926b67297097e7a69f546d50703cdb89531b1615c87f5bb82f00291ca7812f4",
    ),
}
CAPSULE = "-29900"
EARTH = "399"
T0_UTC = "2006-01-15T09:56:42.300"  # primer's clock
COVERAGE_END_UTC = "2006-01-15T10:03:54.81566"  # primer
WGS84_A_KM, WGS84_F = 6378.137, 1 / 298.257223563

# primer checkpoints (s, km, earth-fixed km/s)
CHECKPOINTS = [(40.0, 73.546, 12.2260), (60.0, 54.584, 8.4509), (90.0, 42.163, 2.1660),
               (133.1, 31.663, 0.4194), (137.9, 30.547, 0.3649)]
LAST_H_KM, LAST_SPEED = 4.228, 0.0414  # primer's ~432.516 s row, taken at the exact coverage end

# primer entry crossing at r = 6503.14 km: s, km/s, deg, km, earth-fixed km/s
ENTRY_RADIUS_KM = 6503.14
ENTRY_T_S, ENTRY_SPEED, ENTRY_FPA, ENTRY_H_KM, ENTRY_FIXED = 0.00895, 12.799401, -8.212372, 134.44261, 12.450706

# primer 3 g proxy (s, g)
PROXY_UP_S, PROXY_DOWN_S, PROXY_PEAK_G, PROXY_PEAK_S = 36.683, 117.094, 31.44, 61.0
MU_KM3_S2 = 398600.4418
G0 = 9.80665
DROGUE_TIMER_S = 15.04


def get_kernels(folder: Path) -> None:
    """download, hash check, load"""
    for name, (url, sha) in KERNELS.items():
        path = folder / name
        if not path.exists():
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != sha:
            raise RuntimeError(name + ": sha256 doesn't match")
        spice.furnsh(str(path))


def root(f, a: float, b: float) -> float:
    """bisection, f(a) and f(b) on opposite sides of 0"""
    fa = f(a)
    for _ in range(60):
        m = 0.5 * (a + b)
        fm = f(m)
        if (fm > 0) == (fa > 0):
            a, fa = m, fm
        else:
            b = m
    return 0.5 * (a + b)


def state(et: float, frame: str = "J2000") -> np.ndarray:
    """capsule position, velocity (km, km/s), no light time"""
    return np.asarray(spice.spkezr(CAPSULE, et, frame, "NONE", EARTH)[0])


def proxy_g(et: float, h: float = 0.25) -> float:
    """what an accelerometer would feel (g): velocity change minus gravity"""
    r = state(et)[:3]
    a = (state(et + h)[3:] - state(et - h)[3:]) / (2 * h)
    a = a + MU_KM3_S2 * r / np.linalg.norm(r) ** 3  # take gravity out
    return float(np.linalg.norm(a)) * 1e3 / G0


def crossings(t0: float, h: float) -> list[float]:
    """times the proxy passes 3 g (s after t0)"""
    ts = np.arange(0.0, 200.0, 0.1)
    n = np.array([proxy_g(t0 + t, h) for t in ts]) - 3.0
    hits = np.nonzero(np.diff(np.sign(n)))[0]
    return [root(lambda t: proxy_g(t0 + t, h) - 3.0, ts[i], ts[i + 1]) for i in hits]


def check_entry(t0: float) -> None:
    """find r = 6503.14 km ourselves"""
    t = root(lambda x: np.linalg.norm(state(t0 + x)[:3]) - ENTRY_RADIUS_KM, -5.0, 5.0)
    r, v = np.split(state(t0 + t), 2)
    speed = np.linalg.norm(v)
    fpa = np.degrees(np.arcsin(r @ v / (np.linalg.norm(r) * speed)))
    fixed = state(t0 + t, "ITRF93")
    h = spice.recgeo(fixed[:3], WGS84_A_KM, WGS84_F)[2]
    fixed_speed = np.linalg.norm(fixed[3:])
    ok = (abs(t - ENTRY_T_S) < 0.02 and abs(speed - ENTRY_SPEED) < 0.002 and abs(h - ENTRY_H_KM) < 0.05
          and abs(fixed_speed - ENTRY_FIXED) < 0.002 and abs(fpa - ENTRY_FPA) < 0.001)
    print("ok" if ok else "FAIL", "entry crossing", round(t, 5), "s", round(speed, 6), "km/s", round(fpa, 6),
          "deg", round(h, 5), "km, earth-fixed", round(fixed_speed, 6), "km/s")


def check_proxy(t0: float) -> None:
    """3 g crossings from the SPK, and why the first one is the wrong one"""
    cross = crossings(t0, 0.25)
    if len(cross) != 2:
        print("FAIL proxy crosses 3 g", len(cross), "times")
        return
    up, down = cross
    peak_s = max(np.arange(55.0, 67.0, 0.01), key=lambda t: proxy_g(t0 + t))
    peak_g = proxy_g(t0 + peak_s)
    ok = (abs(up - PROXY_UP_S) < 0.05 and abs(down - PROXY_DOWN_S) < 0.05
          and abs(peak_g - PROXY_PEAK_G) < 0.01 and abs(peak_s - PROXY_PEAK_S) < 0.05)
    print("ok" if ok else "FAIL", "3 g up", round(up, 3), "s, down", round(down, 3), "s, peak",
          round(peak_g, 2), "g at", round(peak_s, 2), "s")

    moved = max(abs(a - b) for a, b in zip(cross, crossings(t0, 0.125)))
    print("ok" if moved < 0.01 else "FAIL", "half step moves crossings", round(moved, 4), "s")

    naive = up + DROGUE_TIMER_S
    print("ok" if naive < peak_s else "FAIL", "first-crossing drogue", round(naive, 2), "s is before the peak,"
          " falling edge gives", round(down + DROGUE_TIMER_S, 2))


def geodetic_state(et: float) -> tuple[float, float, float, float, float, float]:
    """lat, lon, h, v east/north/up at time et"""
    state = spice.spkezr(CAPSULE, et, "ITRF93", "NONE", EARTH)[0]
    lon, lat, h_km = spice.recgeo(state[:3], WGS84_A_KM, WGS84_F)
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    v = np.asarray(state[3:]) * 1e3
    return np.degrees(lat), np.degrees(lon), h_km * 1e3, v @ east, v @ north, v @ up


def main() -> None:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
    get_kernels(folder)

    t0 = spice.str2et(T0_UTC)
    cover = spice.spkcov(str(folder / "sdu_s_src.bsp"), int(CAPSULE))
    t_end = spice.wnfetd(cover, spice.wncard(cover) - 1)[1]
    end_utc = spice.et2utc(t_end, "ISOC", 5)
    print("ok" if end_utc == COVERAGE_END_UTC else "FAIL", "coverage ends", end_utc)
    try:
        spice.spkezr(CAPSULE, t_end + 1.0, "ITRF93", "NONE", EARTH)
        print("FAIL extrapolates past coverage")
    except SpiceyError:
        print("ok no extrapolation")

    worst_h = worst_v = 0.0
    for t_s, h_km, v_kms in CHECKPOINTS + [(t_end - t0, LAST_H_KM, LAST_SPEED)]:
        g = geodetic_state(t0 + t_s)
        worst_h = max(worst_h, abs(g[2] / 1e3 - h_km))
        worst_v = max(worst_v, abs(np.linalg.norm(g[3:]) / 1e3 - v_kms))
    print("ok" if worst_h < 0.001 and worst_v < 1e-4 else "FAIL", "checkpoints within",
          round(worst_h * 1e3, 2), "m,", round(worst_v * 1e3, 3), "m/s, last one at", round(t_end - t0, 5), "s")
    print("t0", T0_UTC, "UTC = et", round(t0, 6), "s TDB past J2000")
    check_entry(t0)
    check_proxy(t0)

    # every second + the last epoch
    times = np.append(np.arange(0.0, t_end - t0, 1.0), t_end - t0)
    rows = np.array([[t, *geodetic_state(t0 + t), t0 + t] for t in times])
    header = "t_s,lat_deg,lon_deg,h_m,v_east_mps,v_north_mps,v_up_mps,et_s"  # et_s: TDB s past J2000
    np.savetxt(OUT, rows, delimiter=",", header=header, comments="",
               fmt=["%.5f", "%.7f", "%.7f", "%.2f", "%.3f", "%.3f", "%.3f", "%.6f"])
    print("wrote", OUT.name)


if __name__ == "__main__":
    main()
