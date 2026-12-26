"""what-if runs"""

import contextlib
import pathlib
import time

import numpy as np

from . import world as W
from . import vehicle as V
from . import atmosphere as A
from .check import (
    east_north_km,
    TARGET_LAT_DEG, TARGET_LON_DEG,
    REAL_LAT_DEG, REAL_LON_DEG,
    REAL_DROGUE_MSL_M, REAL_MAIN_MSL_M, REAL_DROGUE_TO_MAIN_S,
)


OPS_PRE_ENTRY_LAT_LON = (40.3007, 246.4919 - 360.0)  # green circle
OPS_REVISED_LAT_LON = (40.3977, 246.5262 - 360.0)  # red circle
_SPK_TRACK = pathlib.Path(__file__).parent.parent / "data" / "spk_track.csv"

T_END_S = 950.0

CAUSE_NAMES = {W.CAUSE_NONE: "none", W.CAUSE_TIMER: "timer", W.CAUSE_BARO: "baro", W.CAUSE_BOTH: "both", W.CAUSE_FORCED: "forced"}

# bands for the drift breakdown
DRIFT_BANDS_M = [(0.0, 2_000.0), (2_000.0, 5_000.0), (5_000.0, 10_000.0),
                 (10_000.0, 20_000.0), (20_000.0, 28_000.0)]

# baseline
BASE_WORLD = {"USE_WINDS": True, "WIND_SCALE": 1.0}
BASE_ATMOSPHERE = {"WIND_TABLE": "ops_p6"}
BASE_VEHICLE = {"P_TRIP_PA": V.trip_pressure(10.0), "CDA_DROGUE_M2": V.CDA_DROGUE_M2}


@contextlib.contextmanager
def override(module, **values):
    """set module attributes inside a with block"""
    old = {k: getattr(module, k) for k in values}  # fails loudly on a misspelled name
    for k, v in values.items():
        setattr(module, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(module, k, v)


def summarize(df) -> dict:
    """one run -> one row"""

    def col(name: str) -> np.ndarray:
        return np.asarray(df[f"capsule.{name}"].to_list(), dtype=float)

    pos = col("world_pos")[:, 4:7]  
    vel = col("world_vel")[:, 3:6]  
    clock, phase = col("sim_time"), col("phase")
    h = np.asarray(W.geodetic(pos)[0])  # above the WGS 84 ellipsoid, like the sim
    h_msl = h - W.GEOID_N_M

    def first(p) -> int | None:
        hit = phase >= p
        return int(np.argmax(hit)) if hit.any() else None

    k_drogue, k_main, k_land = first(W.DROGUE), first(W.MAIN), first(W.LANDED)
    out = {"landed": k_land is not None}
    out["peak_g"] = float(col("decel_g")[:k_drogue].max())
    if k_drogue is not None:
        v_air = np.linalg.norm(np.asarray(W.air_velocity(pos[k_drogue], vel[k_drogue])))
        out["drogue_t"] = clock[k_drogue]
        out["drogue_km"] = h_msl[k_drogue] / 1e3
        out["drogue_mach"] = float(v_air / A.sound_speed(h_msl[k_drogue]))
    if k_main is not None:
        out["main_t"] = clock[k_main]
        out["main_agl_m"] = h[k_main] - W.GROUND_ELLIPSOID_M
        out["main_cause"] = CAUSE_NAMES.get(float(col("main_cause")[k_main]), "?")
    if k_drogue is not None and k_main is not None:
        h_up, t_up = h_msl[k_drogue:k_main][::-1], clock[k_drogue:k_main][::-1]  # interp needs ascending x
        if h_up[0] < REAL_MAIN_MSL_M and REAL_DROGUE_MSL_M < h_up[-1]:
            out["band_s"] = float(np.interp(REAL_MAIN_MSL_M, h_up, t_up)
                                  - np.interp(REAL_DROGUE_MSL_M, h_up, t_up))  # later - earlier
    if k_land is None:
        return out

    # touchdown between the last two rows, where height above ground hits 0
    a0, a1 = h[k_land - 1] - W.GROUND_ELLIPSOID_M, h[k_land] - W.GROUND_ELLIPSOID_M
    f = a0 / (a0 - a1)
    t_touch = clock[k_land - 1] + f * (clock[k_land] - clock[k_land - 1])
    r_touch = pos[k_land - 1] + f * (pos[k_land] - pos[k_land - 1])
    out["touch_t"] = float(t_touch)
    # speed from the last row before contact: the ground spring already slows the next one
    out["touch_mps"] = float(np.linalg.norm(np.asarray(W.air_velocity(pos[k_land - 1], vel[k_land - 1]))))
    # same row, against the ground: sink straight down, drift sideways with the wind
    r = pos[k_land - 1]
    v_g = np.asarray(W.ground_velocity(r, vel[k_land - 1]))
    up = np.asarray(W.geodetic(r)[1])
    east = np.array([-r[1], r[0], 0.0]) / np.hypot(r[0], r[1])
    north = np.cross(up, east)
    out["touch_sink_mps"] = float(-(v_g @ up))
    out["touch_drift_mps"] = float(np.hypot(v_g @ east, v_g @ north))
    out["touch_drift_deg"] = float(np.degrees(np.arctan2(v_g @ east, v_g @ north)) % 360)  # toward, from north
    lat, lon = (float(x) for x in W.lat_lon(r_touch, t_touch))
    out["lat"], out["lon"] = lat, lon
    out["e_km"], out["n_km"] = east_north_km(lat, lon, TARGET_LAT_DEG, TARGET_LON_DEG)
    out["miss_km"] = float(np.hypot(out["e_km"], out["n_km"]))
    out["brg_deg"] = float(np.degrees(np.arctan2(out["e_km"], out["n_km"])) % 360)
    e_r, n_r = east_north_km(lat, lon, REAL_LAT_DEG, REAL_LON_DEG)
    out["vs_real_km"] = float(np.hypot(e_r, n_r))

    # drift ~ sum of wind * dt by height band
    flight = slice(0, k_land)
    dt = np.diff(clock[: k_land + 1])  # each row's step
    if W.USE_WINDS:
        w_e, w_n = (W.WIND_SCALE * np.asarray(x) for x in A.wind_en(h_msl[flight]))
    else:
        w_e = w_n = np.zeros(k_land)
    out["drift_bands"] = []
    for lo, hi in DRIFT_BANDS_M:
        inside = (h_msl[flight] >= lo) & (h_msl[flight] < hi)
        out["drift_bands"].append((float(np.sum(w_e[inside] * dt[inside]) / 1e3),
                                   float(np.sum(w_n[inside] * dt[inside]) / 1e3)))
    return out


def run_scenario(name: str, world: dict | None = None, vehicle: dict | None = None,
                 atmosphere: dict | None = None) -> dict:
    """run one row"""
    world_settings = {**BASE_WORLD, **(world or {})}
    vehicle_settings = {**BASE_VEHICLE, **(vehicle or {})}
    atmosphere_settings = {**BASE_ATMOSPHERE, **(atmosphere or {})}
    with (override(W, **world_settings), override(V, **vehicle_settings),
          override(A, **atmosphere_settings)):
        t0 = time.perf_counter()
        df = W.run(T_END_S)
        row = summarize(df) 
        row["run_s"] = time.perf_counter() - t0
    row["name"] = name
    print(f"  {name} ({row['run_s']:.0f} s)", flush=True)
    return row


def print_table(rows: list[dict]) -> None:
    def f(row, key, fmt, width):
        return format(row[key], fmt).rjust(width) if key in row else "-".rjust(width)

    head = (f"{'scenario':<38}{'peak g':>7}{'drogue s':>9}{'km MSL':>7}{'Mach':>6}{'main s':>8}"
            f"{'m AGL':>7}{'cause':>6}{'touch s':>8}{'m/s':>6}{'E km':>7}{'N km':>7}{'miss':>6}"
            f"{'brg':>5}{'vs real':>8}{'drop s':>7}")
    print(head)
    print("-" * len(head))
    for r in rows:
        print(f"{r['name']:<38}{f(r, 'peak_g', '.2f', 7)}{f(r, 'drogue_t', '.1f', 9)}"
              f"{f(r, 'drogue_km', '.2f', 7)}{f(r, 'drogue_mach', '.2f', 6)}{f(r, 'main_t', '.1f', 8)}"
              f"{f(r, 'main_agl_m', '.0f', 7)}{f(r, 'main_cause', 's', 6)}{f(r, 'touch_t', '.1f', 8)}"
              f"{f(r, 'touch_mps', '.2f', 6)}{f(r, 'e_km', '+.2f', 7)}{f(r, 'n_km', '+.2f', 7)}"
              f"{f(r, 'miss_km', '.2f', 6)}{f(r, 'brg_deg', '.0f', 5)}{f(r, 'vs_real_km', '.2f', 8)}"
              f"{f(r, 'band_s', '.1f', 7)}")
        if not r["landed"]:
            print(f"{'':<38}never landed")


def main() -> None:
    print("scenarios")
    rows = []

    
    rows.append(run_scenario("pre-entry forecast (no wind)", world={"USE_WINDS": False}))
    rows.append(run_scenario("revised forecast E-2 h (full profile)"))
    rows.append(run_scenario("weakened storm (wind x0.5)", world={"WIND_SCALE": 0.5}))

    
    no_wind, base = rows[0], rows[1]
    if not (no_wind["landed"] and base["landed"]):
        raise RuntimeError("baseline didn't land")
    if np.hypot(base["e_km"] - no_wind["e_km"], base["n_km"] - no_wind["n_km"]) < 1.0:
        raise RuntimeError("wind on/off within 1 km, override not working?")

   
    rows.append(run_scenario("revised, primer's 11-row table", atmosphere={"WIND_TABLE": "primer"}))

    
    rows.append(run_scenario("pre-entry forecast (GRAM-95 nominal)", atmosphere={"WIND_TABLE": "gram_nominal"}))
    gram = rows[-1]

    
    rows.append(run_scenario("cold switch (-10 C)", vehicle={"P_TRIP_PA": V.trip_pressure(-10.0)}))

   
    if "band_s" in base:
        factor = (REAL_DROGUE_TO_MAIN_S / base["band_s"]) ** 2
        cda_capsule = V.CA_SUBSONIC * V.REF_AREA_M2
        cda_drogue = V.CDA_DROGUE_M2 + (factor - 1) * (cda_capsule + V.CDA_DROGUE_M2)
        label = f"drogue+{factor - 1:.0%} total CdA"
        rows.append(run_scenario(label, vehicle={"CDA_DROGUE_M2": cda_drogue}))
        rows.append(run_scenario("cold switch + " + label,
                                 vehicle={"CDA_DROGUE_M2": cda_drogue, "P_TRIP_PA": V.trip_pressure(-10.0)}))
    else:
        print("  no drop time, drogue rows skipped")

    print()
    print_table(rows)
    print(f"drop s: real {REAL_DROGUE_TO_MAIN_S}")

    print()
    print("drift by band, km E / N")
    print(f"{'scenario':<38}" + "".join(f"{f'{lo / 1e3:.0f}-{hi / 1e3:.0f} km':>16}" for lo, hi in DRIFT_BANDS_M)
          + f"{'sum':>16}{'actual':>16}")
    for r in rows[1:]:
        if not r["landed"]:
            continue
        cells = "".join(f"{e:+7.2f} {n:+7.2f} " for e, n in r["drift_bands"])
        se = sum(e for e, _ in r["drift_bands"])
        sn = sum(n for _, n in r["drift_bands"])
        print(f"{r['name']:<38}{cells}{se:+7.2f} {sn:+7.2f} "
              f"{r['e_km'] - no_wind['e_km']:+7.2f} {r['n_km'] - no_wind['n_km']:+7.2f}")

    e_real, n_real = east_north_km(REAL_LAT_DEG, REAL_LON_DEG, TARGET_LAT_DEG, TARGET_LON_DEG)
    de, dn = e_real - no_wind["e_km"], n_real - no_wind["n_km"]
    be, bn = base["e_km"] - no_wind["e_km"], base["n_km"] - no_wind["n_km"]
    print(f"real - no wind {de:+.2f} E {dn:+.2f} N, real/ours east {de / be:.2f} north {dn / bn:.2f}")

    if gram["landed"]:
        spk = np.loadtxt(_SPK_TRACK, delimiter=",", skiprows=1)[-1]
        s_e, s_n = east_north_km(spk[1], spk[2], TARGET_LAT_DEG, TARGET_LON_DEG)
        p_e, p_n = east_north_km(*OPS_PRE_ENTRY_LAT_LON, TARGET_LAT_DEG, TARGET_LON_DEG)
        v_e, v_n = east_north_km(*OPS_REVISED_LAT_LON, TARGET_LAT_DEG, TARGET_LON_DEG)

        def vec(e, n):
            return f"{e:+6.2f} E {n:+6.2f} N = {np.hypot(e, n):5.2f} km @ {np.degrees(np.arctan2(e, n)) % 360:3.0f} deg"

        theirs = {"D_G": (p_e - s_e, p_n - s_n), "D_B": (v_e - s_e, v_n - s_n),
                  "D_B - D_G": (v_e - p_e, v_n - p_n), "D_R": (e_real - s_e, n_real - s_n)}
        ours = {"D_G": (gram["e_km"] - no_wind["e_km"], gram["n_km"] - no_wind["n_km"]),
                "D_B": (be, bn),
                "D_B - D_G": (base["e_km"] - gram["e_km"], base["n_km"] - gram["n_km"]),
                "D_R": (de, dn)}
        names = {"D_G": "GRAM-nominal drift", "D_B": "balloon drift", "D_B - D_G": "revised - pre-entry",
                 "D_R": "real flight's drift"}
        print()
        print("vs ops (fig 10)")
        print(f"{'':<30}{'ops':>40}   {'ours':>40}   {'ours - ops':>16}")
        for key, label in names.items():
            (te, tn), (oe, on) = theirs[key], ours[key]
            print(f"{key + ' ' + label:<30}{vec(te, tn):>40}   {vec(oe, on):>40}   {oe - te:+6.2f} E {on - tn:+6.2f} N")
    print(f"\n{sum(r['run_s'] for r in rows):.0f} s total")


if __name__ == "__main__":
    main()
