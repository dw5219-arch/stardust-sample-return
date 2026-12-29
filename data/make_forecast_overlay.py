"""forecast ellipses and the real landing as an editor map overlay

    uv run python -m data.make_forecast_overlay

Fits the 99% ellipse of each forecast campaign in recovery.FORECASTS (same filter and fit as run.py)
and writes them with the target, the real landing (BET Fig. 3) and the recovery boundary to
assets/overlays/forecast.json. Rerun after new campaigns. The box crosses ranges up to ~3.5 km, so
it's draped on the editor's Cesium terrain (downloaded once, then cached).
"""

import json
from pathlib import Path

import elodin as el
import numpy as np
import polars as pl
from elodin.geodesy import geodetic_to_ecef

from stardust_sim import ellipse as E
from stardust_sim.check import (REAL_LAT_DEG, REAL_LON_DEG, TARGET_LAT_DEG, TARGET_LON_DEG,
                                east_north_km, lat_lon_from_east_north)
from stardust_sim.recovery import FORECASTS, load_polygon
from stardust_sim.world import GROUND_ELLIPSOID_M

HERE = Path(__file__).parent
OUT = HERE.parent / "assets" / "overlays" / "forecast.json"
LIFT_M = 300.0  # clears coarse terrain tiles; ~1-2 px of shift from the 60 km forecast camera
ALT_M = GROUND_ELLIPSOID_M + LIFT_M  # the ellipses sit on the flat lake bed (1269-1284 m)
KINDS = {"pre-entry": "road", "revised": "water"}  # the editor colors lines by kind: tan, blue


def to_points(xy_km, alt=None):
    """km east/north of the target -> [lat, lon, alt] rows"""
    lat, lon = lat_lon_from_east_north(xy_km[:, 0], xy_km[:, 1], TARGET_LAT_DEG, TARGET_LON_DEG)
    alt = np.full(len(lat), ALT_M) if alt is None else alt
    return [[round(float(a), 6), round(float(b), 6), round(float(c), 1)] for a, b, c in zip(lat, lon, alt)]


def densify(corners_km, step_km=1.0):
    """closed outline with a point every step_km, so it follows the ground"""
    pts = []
    for p, q in zip(corners_km, np.roll(corners_km, -1, axis=0)):
        n = int(np.ceil(np.linalg.norm(q - p) / step_km))
        pts.append(p + np.linspace(0.0, 1.0, n, endpoint=False)[:, None] * (q - p))
    return np.vstack(pts + [corners_km[:1]])


def terrain_alt(xy_km):
    """cesium world terrain height under each point, plus the lift"""
    center = geodetic_to_ecef(np.radians(TARGET_LAT_DEG), np.radians(TARGET_LON_DEG), 0.0)
    heights = el.terrain_heightmap(center, (110e3, 110e3), 1000.0, asset_id=1)  # what Terrain.aerial() draws
    lat, lon = lat_lon_from_east_north(xy_km[:, 0], xy_km[:, 1], TARGET_LAT_DEG, TARGET_LON_DEG)
    samples = [heights.sample_geodetic(np.radians(a), np.radians(b)) for a, b in zip(lat, lon)]
    assert all(bool(s.valid) for s in samples), "box runs off the height grid"
    return np.array([float(s.height_m) for s in samples]) + LIFT_M


def main():
    labels = [["Target", round(TARGET_LAT_DEG, 6), round(TARGET_LON_DEG, 6), ALT_M],
              ["Real landing", round(REAL_LAT_DEG, 6), round(REAL_LON_DEG, 6), ALT_M]]
    lines = []
    real = np.array(east_north_km(REAL_LAT_DEG, REAL_LON_DEG, TARGET_LAT_DEG, TARGET_LON_DEG))
    for name, campaign in FORECASTS.items():
        df, _ = E.load(campaign)
        landed = df.filter((pl.col("status") == "ok") & pl.col("landed").fill_null(False))
        fit = E.fit_ellipse(landed.select(["e_km", "n_km"]).to_numpy())
        lines.append({"kind": KINDS[name], "points": to_points(E.ellipse_outline(fit))})
        inside = E.mahalanobis(real, fit)[0] <= fit["k"]
        print(name, campaign, round(fit["major_km"], 1), "x", round(fit["minor_km"], 1), "km,",
              "real landing", "inside" if inside else "outside")

    box = densify(load_polygon(HERE / "recovery_boundary.csv"))
    alt = terrain_alt(box)
    lines.append({"kind": "airport", "points": to_points(box, alt)})
    print("box", len(box), "points, draped", round(alt.min()), "to", round(alt.max()), "m")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"source": "Stardust forecast campaigns (mc/out)",
                               "labels": labels, "lines": lines}))
    print("wrote", OUT, len(labels), "labels,", sum(len(line["points"]) for line in lines), "points")


if __name__ == "__main__":
    main()
