"""entry-day atmosphere from NRLMSIS 2.1"""

from pathlib import Path

import numpy as np
import pymsis

HERE = Path(__file__).resolve().parent
OUT = HERE / "msis_2006-01-15.csv"

# ~38 s after entry, mid-track
DATE = np.datetime64("2006-01-15T09:57:20")
LAT_DEG = 41.0
LON_DEG = -118.0
MSIS_VERSION = 2.1

ALTS_KM = np.arange(0.0, 151.0, 1.0)  # above WGS 84
BOLTZMANN = 1.380649e-23

# P = n k T, n summed over these
SPECIES = [
    pymsis.Variable.N2,
    pymsis.Variable.O2,
    pymsis.Variable.O,
    pymsis.Variable.HE,
    pymsis.Variable.H,
    pymsis.Variable.AR,
    pymsis.Variable.N,
]


def main() -> None:
    out = np.squeeze(pymsis.calculate(DATE, LON_DEG, LAT_DEG, ALTS_KM, version=MSIS_VERSION))

    rho = out[:, pymsis.Variable.MASS_DENSITY]
    T = out[:, pymsis.Variable.TEMPERATURE]
    n = np.nansum(np.stack([out[:, s] for s in SPECIES]), axis=0)  # nan where msis doesn't model a species
    P = n * BOLTZMANN * T

    if not (np.all(np.isfinite(rho)) and np.all(np.diff(rho) < 0)):
        raise SystemExit("bad msis density")

    rows = np.column_stack([ALTS_KM * 1000.0, rho, T, P])
    np.savetxt(OUT, rows, delimiter=",", header="alt_m,rho_kgm3,T_K,P_Pa", comments="",
               fmt=["%.0f", "%.6e", "%.3f", "%.6e"])
    print("wrote", OUT.name)


if __name__ == "__main__":
    main()
