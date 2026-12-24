"""attitude grading and the spin study

    uv run python -m stardust_sim.attitude [--quick]
"""

import argparse
import csv
import pathlib
import time

import numpy as np

from . import world as W
from . import vehicle as V
from . import atmosphere as A
from .check import rotation_matrix, angle_between
from .scenario import override

ROOT = pathlib.Path(__file__).parent.parent
OUT = ROOT / "out" / "attitude"

REQ_ENTRY_DEG = 10.0
REQ_PEAK_HEATING_DEG = 10.0
REQ_DROGUE_DEG = 30.0
HEAT_PULSE_FRACTION = 0.5
DROGUE_WINDOW_S = 2.0
T_RUN_S = 140.0


# grading
def channels(df) -> dict:
    """alpha, heating, mach etc per row"""
    def col(name: str) -> np.ndarray:
        return np.asarray(df[f"capsule.{name}"].to_list(), dtype=float)

    wp, wv = col("world_pos"), col("world_vel")
    nose = rotation_matrix(wp[:, :4])[:, :, 0]
    v_air = np.asarray(W.air_velocity(wp[:, 4:7], wv[:, 3:6]))
    h = np.asarray(W.geodetic(wp[:, 4:7])[0])
    speed = np.linalg.norm(v_air, axis=1)
    return {
        "t": col("sim_time").ravel(),
        "alpha_deg": np.degrees(angle_between(nose, v_air)),
        "heating": np.asarray(W.stagnation_heating(h, speed)),
        "mach": speed / np.asarray(A.sound_speed(h - W.GEOID_N_M)),
        "kn": np.asarray(W.knudsen(h)),
        "h_km": h / 1e3,
        "phase": col("phase").ravel(),
    }


def grade(ch: dict) -> dict:
    """alpha at entry, peak heating and drogue"""
    alpha, q, t = ch["alpha_deg"], ch["heating"], ch["t"]
    reached = ch["phase"] >= W.DROGUE
    if not reached.any():
        raise RuntimeError("the run ended before the drogue: raise T_RUN_S")
    k_d = int(np.argmax(reached))
    k_q = int(np.argmax(q[:k_d]))
    pulse = np.flatnonzero(q[:k_d] >= HEAT_PULSE_FRACTION * q[k_q])
    window = slice(max(0, k_d - int(round(DROGUE_WINDOW_S * W.SIM_HZ))), k_d + 1)
    g = {
        "alpha_entry": float(alpha[0]),
        "alpha_thin_max": float(alpha[: k_q + 1].max()),
        "alpha_heating": float(alpha[pulse].max()),
        "alpha_at_heating_peak": float(alpha[k_q]),
        "alpha_drogue": float(alpha[window].max()),
        "alpha_at_drogue": float(alpha[k_d]),
        "alpha_max_before_drogue": float(alpha[:k_d].max()),
        "t_heating": float(t[k_q]),
        "mach_heating": float(ch["mach"][k_q]),
        "h_heating_km": float(ch["h_km"][k_q]),
        "heating_w_cm2": float(q[k_q]) / 1e4,
        "pulse_s": (float(t[pulse[0]]), float(t[pulse[-1]])),
        "t_drogue": float(t[k_d]),
        "mach_drogue": float(ch["mach"][k_d]),
    }
    g["pass_entry"] = g["alpha_entry"] < REQ_ENTRY_DEG
    g["pass_heating"] = g["alpha_heating"] < REQ_PEAK_HEATING_DEG
    g["pass_drogue"] = g["alpha_drogue"] < REQ_DROGUE_DEG
    return g


def fly(vehicle: dict, t_end_s: float = T_RUN_S) -> tuple[dict, dict]:
    """one flight to the drogue with vehicle overrides"""
    with override(V, **vehicle):
        ch = channels(W.run(t_end_s))
    return ch, grade(ch)


# spin study
SPINS_RPM = (5.0, 10.0, 13.5, 16.0, 30.0, 60.0)
PHASES_DEG = tuple(float(p) for p in range(0, 360, 45))
CLEAN_MASS = {"CG_OFFSET_M": (0.0, 0.0, 0.0), "INERTIA_OFF_DIAG_KGM2": (0.0, 0.0, 0.0)}
POINTING = {"POINTING_ERROR_DEG": V.POINTING_3SIGMA_DEG}
TIPOFF = {"TIPOFF_RATE_DEG_S": V.TIPOFF_3SIGMA_DEG_S}
DISTURBANCES = {
    "none (clean mass)": (CLEAN_MASS, False),
    "pointing 2 deg": ({**CLEAN_MASS, **POINTING}, True),
    "tip-off 6 deg/s": ({**CLEAN_MASS, **TIPOFF}, True),
    "pointing + tip-off": ({**CLEAN_MASS, **POINTING, **TIPOFF}, True),
    "Table 3 mass (nominal)": ({}, False),
    "everything": ({**POINTING, **TIPOFF}, True),
    "everything, spin-tunnel inertia": ({**POINTING, **TIPOFF, "INERTIA_KGM2": V.INERTIA_SPIN_TUNNEL_KGM2}, True),
}
HEADLINE = [
    ("5 rpm, everything", 5.0, "everything"),
    ("13.5 rpm, nominal", 13.5, "Table 3 mass (nominal)"),
    ("13.5 rpm, everything", 13.5, "everything"),
    ("16 rpm, everything", 16.0, "everything"),
]
GRADED = [("alpha_entry", "entry"), ("alpha_thin_max", "thin air"), ("alpha_heating", "peak heating"),
          ("alpha_drogue", "drogue")]


def run_study(spins, phases) -> tuple[list[dict], dict]:
    """every spin/disturbance/phase combination"""
    rows, histories = [], {}
    plan = [(s, name, p) for s in spins for name, (_, phased) in DISTURBANCES.items()
            for p in (phases if phased else (0.0,))]
    t0 = time.time()
    for i, (spin, name, phase) in enumerate(plan):
        settings, _ = DISTURBANCES[name]
        vehicle = {**settings, "SPIN_RAD_S": spin * 2 * np.pi / 60,
                   "POINTING_PHASE_DEG": phase, "TIPOFF_PHASE_DEG": phase}
        ch, g = fly(vehicle)
        rows.append({"spin_rpm": spin, "disturbance": name, "phase_deg": phase,
                     **{k: v for k, v in g.items() if k != "pulse_s"}})
        histories[(spin, name, phase)] = (ch["t"], ch["alpha_deg"], g)
        if (i + 1) % 20 == 0 or i + 1 == len(plan):
            print(f"{i + 1}/{len(plan)} ({time.time() - t0:.0f} s)", flush=True)
    return rows, histories


def worst(rows: list[dict], spin: float, name: str) -> dict:
    """worst alpha over the phases"""
    sel = [r for r in rows if r["spin_rpm"] == spin and r["disturbance"] == name]
    out = {key: max(r[key] for r in sel) for key, _ in GRADED}
    out["phase_worst_heating"] = max(sel, key=lambda r: r["alpha_heating"])["phase_deg"]
    out["phase_worst_thin"] = max(sel, key=lambda r: r["alpha_thin_max"])["phase_deg"]
    out["n"] = len(sel)
    return out


def summary(rows: list[dict], spins) -> list[str]:
    """the printed table"""
    lines = ["worst alpha over directions, deg",
             f"limits: entry {REQ_ENTRY_DEG:g}, heating {REQ_PEAK_HEATING_DEG:g}, drogue {REQ_DROGUE_DEG:g}", ""]
    header = f"  {'rpm':>6}{'entry':>8}{'thin':>8}{'heat':>8}{'drogue':>8}"
    for name in DISTURBANCES:
        lines.append(f"{name} ({worst(rows, spins[0], name)['n']} directions)")
        lines.append(header)
        for s in spins:
            w = worst(rows, s, name)
            fails = [label for (key, label), lim in zip(
                [GRADED[0], GRADED[2], GRADED[3]], (REQ_ENTRY_DEG, REQ_PEAK_HEATING_DEG, REQ_DROGUE_DEG))
                if w[key] >= lim]
            verdict = "ok" if not fails else "FAIL " + ", ".join(fails)
            lines.append(f"  {s:6g}{w['alpha_entry']:8.1f}{w['alpha_thin_max']:8.1f}{w['alpha_heating']:8.1f}"
                         f"{w['alpha_drogue']:8.1f}  {verdict}")
        lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="5 / 13.5 / 16 rpm, 4 directions")
    args = parser.parse_args()
    spins = (5.0, 13.5, 16.0) if args.quick else SPINS_RPM
    phases = PHASES_DEG[::2] if args.quick else PHASES_DEG
    rows, _ = run_study(spins, phases)
    lines = summary(rows, spins)
    print("\n".join(lines))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "spin_study.txt").write_text("\n".join(lines) + "\n")
    with open(OUT / "spin_study.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name in ("spin_study.txt", "spin_study.csv"):
        print(f"saved {(OUT / name).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
