"""two-scale density constants along the track (GRAM-80, NASA CR-3256)"""

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRACK = HERE / "spk_track.csv"
OUT = HERE / "gram80_density_scales.csv"

GRID_M = np.arange(0.0, 140_000.0 + 1e-9, 500.0)  # = dispersions.py's density grid

# CR-3256 p. B-58: large-scale density variance fraction
F_LATS_DEG = np.array([10.0, 30.0, 50.0, 70.0, 90.0])
F_HEIGHTS_KM = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90,
                         100, 120, 140, 160, 180, 200], dtype=float)
F_LARGE_PER_MILL = np.array([
    [633, 504, 414, 361, 341],   # 0 km
    [617, 522, 455, 417, 401],   # 5
    [601, 540, 497, 472, 461],   # 10
    [586, 557, 538, 527, 522],   # 15
    [570, 575, 579, 582, 582],   # 20
    [616, 613, 611, 611, 610],   # 25
    [500, 591, 656, 695, 707],   # 30
    [459, 613, 722, 788, 810],   # 35
    [508, 654, 758, 821, 841],   # 40
    [534, 670, 766, 824, 844],   # 45
    [491, 649, 762, 830, 853],   # 50
    [483, 636, 746, 812, 834],   # 55
    [587, 673, 734, 771, 784],   # 60
    [681, 710, 730, 742, 747],   # 65
    [648, 663, 673, 679, 681],   # 70
    [615, 615, 615, 615, 615],   # 75
    [571, 571, 571, 571, 571],   # 80
    [526, 526, 526, 526, 526],   # 85
    [482, 482, 482, 482, 482],   # 90
    [393, 393, 393, 393, 393],   # 100
    [328, 328, 328, 328, 328],   # 120
    [262, 262, 262, 262, 262],   # 140
    [197, 197, 197, 197, 197],   # 160 (p. B-59)
    [131, 131, 131, 131, 131],   # 180
    [66, 66, 66, 66, 66],        # 200
], dtype=float)


def f_large(h_km: float, lat_deg: float) -> float:
    """large-scale share of density variance"""
    by_height = np.array([np.interp(abs(lat_deg), F_LATS_DEG, row) for row in F_LARGE_PER_MILL])
    return float(np.interp(h_km, F_HEIGHTS_KM, by_height)) / 1000.0


# CR-3256 p. D-36: scales (km)
def scales_km(h_km, lat_deg):
    """GRAM-80 correlation lengths in km"""
    dphi = (90.0 - np.abs(lat_deg)) ** 2
    dhgt = np.minimum(0.22 + 0.00258 * np.abs(h_km) ** 1.5, 5.0)
    lz_small = (11.0 - 2.102e-4 * dphi) * dhgt
    lz_large = (20.7 - 1.346e-3 * dphi) * dhgt
    lh_small = np.minimum(20.0 + 0.0125 * h_km * h_km, 400.0)
    lh_large = 900.0 + 6.0 * h_km
    return lz_small, lz_large, lh_small, lh_large


def main() -> None:
    names = TRACK.read_text().splitlines()[0].split(",")
    col = dict(zip(names, np.loadtxt(TRACK, delimiter=",", skiprows=1, unpack=True)))
    t, h, lat = col["t_s"], col["h_m"], col["lat_deg"]
    if np.any(np.diff(h) >= 0):
        raise RuntimeError("track must descend")
    v_side = np.hypot(col["v_east_mps"], col["v_north_mps"])
    x = np.concatenate([[0.0], np.cumsum(0.5 * (v_side[1:] + v_side[:-1]) * np.diff(t))])  # m sideways

    # dx/dz along the track
    inside = GRID_M[(GRID_M >= h.min()) & (GRID_M <= h.max())]
    x_inside = np.interp(inside, h[::-1], x[::-1])  # np.interp needs ascending heights
    dxdz = np.interp(GRID_M, inside, np.abs(np.gradient(x_inside, inside)))
    lat_grid = np.interp(GRID_M, h[::-1], lat[::-1])

    h_km = GRID_M / 1000.0
    lz_s, lz_l, lh_s, lh_l = scales_km(h_km, lat_grid)
    leff_s = 1.0 / np.sqrt((dxdz / lh_s) ** 2 + (1.0 / lz_s) ** 2)
    leff_l = 1.0 / np.sqrt((dxdz / lh_l) ** 2 + (1.0 / lz_l) ** 2)
    f = np.array([f_large(hk, la) for hk, la in zip(h_km, lat_grid)])

    header = ["alt_m,lat_deg,f_large,lz_small_m,lz_large_m,lh_small_m,lh_large_m,dxdz,leff_small_m,leff_large_m"]
    lines = [
        f"{a:.0f},{la:.4f},{fl:.4f},{1e3 * s1:.1f},{1e3 * s2:.1f},{1e3 * s3:.1f},{1e3 * s4:.1f},{d:.4f},"
        f"{1e3 * e1:.1f},{1e3 * e2:.1f}"
        for a, la, fl, s1, s2, s3, s4, d, e1, e2 in zip(GRID_M, lat_grid, f, lz_s, lz_l, lh_s, lh_l, dxdz, leff_s, leff_l)
    ]
    OUT.write_text("\n".join(header + lines) + "\n")
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
