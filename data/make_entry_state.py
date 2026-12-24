"""entry state J2000 -> CIRS with astropy"""

from pathlib import Path

import erfa
import numpy as np
from astropy import units as u
from astropy.coordinates import CIRS, GCRS, ITRS, CartesianDifferential, CartesianRepresentation
from astropy.time import Time

HERE = Path(__file__).resolve().parent
OUT = HERE / "entry_state_cirs.csv"

# primer's state (#1096)
POS_J2000_KM = np.array([-3719.014463, 3134.507601, 4316.783917])
VEL_J2000_KMS = np.array([-7.79714624, -9.88824903, -2.29166018])
EPOCH_UTC = "2006-01-15T09:56:42.30895"

PRIMER_H_KM = 134.44261
PRIMER_ROTATING_SPEED_KMS = 12.450706

A_M = 6_378_137.0
F = 1 / 298.257223563


def main() -> None:
    t = Time(EPOCH_UTC, scale="utc")

    # GCRS ~ J2000 (frame bias < 1 m here)
    rep = CartesianRepresentation(POS_J2000_KM * u.km).with_differentials(
        CartesianDifferential(VEL_J2000_KMS * u.km / u.s))
    gcrs = GCRS(rep, obstime=t)

    cirs = gcrs.transform_to(CIRS(obstime=t))
    pos = cirs.cartesian.xyz.to_value(u.m)
    vel = cirs.cartesian.differentials["s"].d_xyz.to_value(u.m / u.s)

    # ERA from UT1
    ut1 = t.ut1
    era = float(erfa.era00(ut1.jd1, ut1.jd2))  # rad

    # self-check through ITRS
    itrs = gcrs.transform_to(ITRS(obstime=t))
    x, y, z = itrs.cartesian.xyz.to_value(u.m)
    _, _, h = erfa.gc2gde(A_M, F, np.array([x, y, z]))
    v_fixed = np.linalg.norm(itrs.cartesian.differentials["s"].d_xyz.to_value(u.km / u.s))

    print(f"height {h - PRIMER_H_KM * 1e3:+.0f} m, speed {(v_fixed - PRIMER_ROTATING_SPEED_KMS) * 1e3:+.3f} m/s vs primer")

    row = np.concatenate([pos, vel, [era]])[None, :]
    np.savetxt(OUT, row, delimiter=",", header="x_m,y_m,z_m,vx_mps,vy_mps,vz_mps,era0_rad", comments="",
               fmt=["%.3f"] * 3 + ["%.6f"] * 3 + ["%.12f"])
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
