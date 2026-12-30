"""landing forecast

    uv run python -m stardust_sim.run [revised|pre_entry|weakened|reconstruct|slc|reconstruct_slc]
"""

import sys

import numpy as np
import polars as pl

from . import world as W
from . import atmosphere as A
from . import vehicle as V
from . import ellipse as E
from . import scenario as S
from . import attitude as AT
from .check import east_north_km, TARGET_LAT_DEG, TARGET_LON_DEG, REAL_LAT_DEG, REAL_LON_DEG

# real chutes seen open (s after 09:56:42.3); our t = 0 is 0.00895 s later
REAL_DROGUE_S, REAL_MAIN_S = 137.9, 469.2
CLOCK_OFFSET_S = 0.00895
PROXY_FALL_S = 117.094  # primer: SPK 3 g proxy, falling crossing
# real flight: BET peak g, primer drogue height/mach, tracking main height
REAL = {"peak_g": 32.89, "drogue_t": REAL_DROGUE_S, "drogue_km": 31.03, "drogue_mach": 1.23,
        "main_t": REAL_MAIN_S, "main_km": 3.428, "vs_real_km": 0.0}

# case: (world settings, atmosphere settings, campaign folder)
CASES = {
    "revised": ({}, {}, "revised_10k"),
    "pre_entry": ({}, {"WIND_TABLE": "gram_nominal"}, "pre_entry_10k"),
    "weakened": ({"WIND_SCALE": 0.5}, {}, "truth_weakened_2k"),
    "reconstruct": ({"FORCED_DROGUE_S": REAL_DROGUE_S - CLOCK_OFFSET_S,
                     "FORCED_MAIN_S": REAL_MAIN_S - CLOCK_OFFSET_S}, {}, None),
    # after the fact: winds the SLC balloon measured ~2 h after landing, sequencer deciding / real chute times
    "slc": ({}, {"WIND_TABLE": "slc_12z"}, None),
    "reconstruct_slc": ({"FORCED_DROGUE_S": REAL_DROGUE_S - CLOCK_OFFSET_S,
                         "FORCED_MAIN_S": REAL_MAIN_S - CLOCK_OFFSET_S}, {"WIND_TABLE": "slc_12z"}, None),
}
SHOW = ["peak_g", "drogue_t", "drogue_mach", "main_t", "main_cause", "touch_t", "touch_mps",
        "touch_sink_mps", "touch_drift_mps", "touch_drift_deg",
        "alpha_entry", "alpha_heating", "alpha_drogue", "lat", "lon", "miss_km", "vs_real_km"]
COMPARE = ["peak_g", "drogue_t", "drogue_km", "drogue_mach", "alpha_drogue", "main_t", "main_km",
           "touch_t", "touch_mps", "miss_km", "vs_real_km"]


def fly(case):
    """nominal flight for a case"""
    world, atmosphere, _ = CASES[case]
    with (S.override(W, **{**S.BASE_WORLD, **world}), S.override(V, **S.BASE_VEHICLE),
          S.override(A, **{**S.BASE_ATMOSPHERE, **atmosphere})):
        df = W.run(S.T_END_S)
        row = S.summarize(df) | AT.grade(AT.channels(df))
    t = df["capsule.sim_time"].to_numpy()
    row["fall_t"] = float(df["capsule.t_fall"].to_numpy().max())  # g-switch opened, timer started
    row["open_t"] = float(t[np.argmax(df["capsule.chute_open"].to_numpy() > 0.5)])  # drogue fully out
    return row


def num(x):
    return "-" if x is None else str(round(float(np.squeeze(x)), 2))


def compare():
    """sequencer's own timing vs chutes forced at the real times"""
    blind, forced = fly("revised"), fly("reconstruct")
    for row in (blind, forced):
        row["main_km"] = (row["main_agl_m"] + W.GROUND_MSL_M) / 1e3
    print("".ljust(14), "blind".rjust(9), "forced".rjust(9), "real".rjust(9))
    for key in COMPARE:
        print(key.ljust(14), num(blind.get(key)).rjust(9), num(forced.get(key)).rjust(9),
              num(REAL.get(key)).rjust(9))

    # switch edge: three different numbers, none of them a measurement
    print()
    print("g-switch opens: proxy", PROXY_FALL_S, "blind", num(blind["fall_t"]),
          "real", num(REAL_DROGUE_S - V.DROGUE_TIMER_S), "if no delays")
    print("drogue: command", num(blind["drogue_t"]), "full", num(blind["open_t"]),
          "after the", V.FILL_S, "s fill ramp")
    print("if the switch opened at the proxy edge, delays add up to",
          num(REAL_DROGUE_S - PROXY_FALL_S - V.DROGUE_TIMER_S), "s")


def main():
    case = sys.argv[1] if len(sys.argv) > 1 else "revised"
    if case == "reconstruct":
        compare()
        return
    row = fly(case)
    lo, hi = E.DROGUE_MACH
    ok = (row["peak_g"] < E.PEAK_G_MAX and lo < row["drogue_mach"] < hi
          and row["pass_entry"] and row["pass_heating"] and row["pass_drogue"])

    print(case)
    for key in SHOW:
        value = row[key]
        print(" ", key, value if isinstance(value, str) else round(float(np.squeeze(value)), 2))
    print("  requirements", "pass" if ok else "FAIL")

    if CASES[case][2] is None:
        return
    folder = E.OUT / CASES[case][2]
    if not (folder / "results.csv").exists():
        return
    df, _ = E.load(folder.name)
    landed = df.filter((pl.col("status") == "ok") & pl.col("landed").fill_null(False))
    fit = E.fit_ellipse(landed.select(["e_km", "n_km"]).to_numpy())
    real = np.array(east_north_km(REAL_LAT_DEG, REAL_LON_DEG, TARGET_LAT_DEG, TARGET_LON_DEG))
    inside = E.mahalanobis(real, fit)[0] <= fit["k"]
    print("  99% ellipse", round(fit["major_km"], 1), "x", round(fit["minor_km"], 1), "km,",
          "real landing", "inside" if inside else "OUTSIDE")
    print("  touch_t sd", round(landed["touch_t"].std(), 1), "s over", landed.height, "runs")


if __name__ == "__main__":
    main()
