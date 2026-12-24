"""capsule numbers and sources"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from . import atmosphere as A
# ---- Mass and size
# 45.8 kg: reconstruction slides (NTRS 20080013470, p. 2)
MASS_KG = 45.8

# 32 in: aero paper (NTRS 20040105538, p. 2)
DIAMETER_M = 0.8128

REF_AREA_M2 = np.pi * DIAMETER_M**2 / 4

# ---- Aerodynamics: Mitcheltree et al., NTRS 20040105538

# Fig. 15 database line
_CA_VS_MACH = np.array([
    # Mach   C_A
    [0.16, 0.872],
    [0.50, 0.911],
    [0.70, 0.950],
    [0.80, 0.987],
    [0.90, 1.019],
    [0.95, 1.044],
    [1.00, 1.077],
    [1.05, 1.142],
    [1.10, 1.204],
    [1.15, 1.276],
    [1.20, 1.334],
    [1.30, 1.363],
    [1.60, 1.428],
    [2.00, 1.483],
    [2.20, 1.500],
    [3.00, 1.493],
    [4.00, 1.455],
    [7.00, 1.461],
    [10.0, 1.477],
    [35.4, 1.483],
])
CA_MACH = _CA_VS_MACH[:, 0]
CA_BY_MACH = _CA_VS_MACH[:, 1]

# knudsen bridge (Eqs. 1-2): continuum below Kn 0.001, free molecular above 10
KN_CONTINUUM = 0.001
KN_FREE_MOLECULAR = 10.0
# Fig. 3 end point
CA_FREE_MOLECULAR = 2.061

# DSMC test points, Table 1 (only used by check.py)
_CA_VS_ALT = np.array([
    # altitude m   C_A
    [76.0e3, 1.525],
    [83.7e3, 1.543],
    [92.0e3, 1.640],
    [100.9e3, 1.822],
    [120.5e3, 1.974],
    [134.7e3, 2.019],
])
CA_ALT_M = _CA_VS_ALT[:, 0]  # altitudes, lowest first
CA_BY_ALT = _CA_VS_ALT[:, 1]
CA_SCALE = 1.0  # for dispersions
CA_SUBSONIC = CA_BY_MACH[0]
CA_HYPERSONIC = CA_BY_MACH[-1]
CA_FREE_MOLECULAR = 2.061
# ---- Parachutes
# drogue CdA 2.24 ft^2, spin tunnel tests (NTRS 19970017058, p. 10)
CDA_DROGUE_M2 = 2.24 * 0.09290304  # ft^2 -> m^2: ~0.208

# 8.2 m, press kit p. 29
MAIN_DIAMETER_M = 8.2
MAIN_AREA_M2 = np.pi * MAIN_DIAMETER_M**2 / 4  # ~52.8 m^2, nominal canopy area

LANDING_SPEED_MPS = 4.5

# CD_MAIN backed out from the landing speed (not measured)
_RHO_SEA_LEVEL = 1.225  # kg/m^3
_G0 = 9.80665  # m/s^2
_CDA_FOR_LANDING_SPEED = 2 * MASS_KG * _G0 / (_RHO_SEA_LEVEL * LANDING_SPEED_MPS**2)
CD_MAIN = (_CDA_FOR_LANDING_SPEED - CA_SUBSONIC * REF_AREA_M2) / MAIN_AREA_M2  # ~0.68, derived
CDA_MAIN_M2 = CD_MAIN * MAIN_AREA_M2  # ~35.4 m^2

# PLACEHOLDER, no source for the fill time
FILL_S = 1.0

# ---- Parachute sequencer settings 
# AIAA-2008-1198, NTRS 20080008567, p. 2
G_TRIP_G = 3.0
DROGUE_TIMER_S = 15.04
MIN_ARMED_S = 10.0  # ASSUMPTION
MAIN_TIMER_S = 350.6
P_MAIN_PA = 10.11 * 6894.757  # 10.11 psi

# baroswitch temperature shift, BET p. 6 (-10 C value inferred from the flight)

BARO_TEMP_C = np.array([-25.0, -10.0, 10.0, 35.0])
BARO_SHIFT_M = np.array([520.0, 328.0, 0.0, -350.0])
AVIONICS_TEMP_C = 10.0

# -------- mass properties -----------
# body axes: x points out through the nose along the symmetry axis, y and z are the two transverse axes
# Ref 5 (NTRS 19970026977) Table 3, mass kept at 45.8
INERTIA_KGM2 = (2.163, 1.595, 1.4991)  # Ixx (spin), Iyy, Izz, kg m^2: Ref 5 Table 3
# spin tunnel tensor (NTRS 19970017058 Table 1), sensitivity case
INERTIA_SPIN_TUNNEL_KGM2 = (2.20, 1.78, 1.71)
# Table 3 products, ASSUMPTION: CAD products, so negated for elodin
PRODUCTS_OF_INERTIA_KGM2 = (0.00181, 0.00221, 0.00437)
INERTIA_OFF_DIAG_KGM2 = tuple(-p for p in PRODUCTS_OF_INERTIA_KGM2)
SPIN_RPM = 13.5  # BET p. 2
SPIN_RAD_S = SPIN_RPM * 2 * np.pi / 60  # rpm -> rad/s: ~1.414
CG_FROM_NOSE_M = 0.2831
# cg off the axis, Ref 5 Table 3 (y/z taken as ours, ASSUMPTION)
CG_OFFSET_M = (0.0, 0.000396, -0.002715)

# ---- entry disturbances, Ref 5 Table 1 (3 sigma); all zero = nominal
POINTING_3SIGMA_DEG = 2.0
TIPOFF_3SIGMA_DEG_S = 6.0
POINTING_ERROR_DEG = 0.0
POINTING_PHASE_DEG = 0.0
TIPOFF_RATE_DEG_S = 0.0
TIPOFF_PHASE_DEG = 0.0

# ---- heating: nose radius from the aero paper p. 2, Sutton & Graves (NASA TR R-376)
NOSE_RADIUS_M = 0.2286
SUTTON_GRAVES_K = 1.7415e-4

# ---- normal force and moment: aero paper Figs. 2, 7, 16-17, Table 5 (data/digitize_aero.py)
# ASSUMPTIONS: continuum C_m keeps its shape below Mach 12, C_N ~ sin(alpha) past 10 deg


def _read_csv(name: str, columns: tuple[str, ...]) -> tuple[np.ndarray, ...]:
    """columns from a data csv"""
    path = Path(__file__).resolve().parent.parent / "data" / name
    lines = [line for line in path.read_text().splitlines() if line and not line.startswith("#")]
    header = lines[0].split(",")
    rows = [line.split(",") for line in lines[1:]]
    return tuple(np.array([float(r[header.index(c)]) for r in rows]) for c in columns)


FM_ALPHA_DEG, FM_CA, FM_CN, FM_CM_NOSE = _read_csv(
    "aero_free_molecular.csv", ("alpha_deg", "ca", "cn", "cm_nose"))
M7_ALPHA_DEG, CM36_FM, CM36_KN0136, CM36_KN003, CM36_CONT = _read_csv(
    "aero_moment_cg036.csv", ("alpha_deg", "cm_fm", "cm_kn0136", "cm_kn003", "cm_cont"))
A5_MACH, A5_CN, A5_CM_NOSE = _read_csv("aero_alpha5_mach.csv", ("mach", "cn", "cm_nose"))

CM_REF_X_D = 0.36
ALPHA_DATA_MAX_DEG = 90.0  # Fig. 7 ends here
ALPHA_REF_DEG = 5.0

CM36_REF_BY_MACH = A5_CM_NOSE + CM_REF_X_D * A5_CN
CM_MACH_SCALE = CM36_REF_BY_MACH / np.interp(ALPHA_REF_DEG, M7_ALPHA_DEG, CM36_CONT)

# ASSUMPTION: no pitch damping (no published value, Ref 5 only gives +-0.15)
CMQ = 0.0


def bridge_weight(kn):
    """knudsen bridge weight, 0 continuum to 1 free molecular"""
    kn = jnp.clip(kn, KN_CONTINUUM, KN_FREE_MOLECULAR)
    return jnp.sin(jnp.pi * (3.0 / 8.0 + jnp.log10(kn) / 8)) ** 2


def _alpha_deg(alpha):
    """alpha in degrees, clipped to the data"""
    return jnp.clip(jnp.degrees(alpha), 0.0, ALPHA_DATA_MAX_DEG)


def axial_ratio(alpha, kn):
    """C_A(alpha) / C_A(0)"""
    a = _alpha_deg(alpha)
    fm = jnp.interp(a, FM_ALPHA_DEG, FM_CA) / FM_CA[0]
    cont = jnp.cos(jnp.radians(a)) ** 2
    return cont + (fm - cont) * bridge_weight(kn)


def normal_coefficient(alpha, mach, kn):
    """C_N"""
    a = _alpha_deg(alpha)
    fm = jnp.interp(a, FM_ALPHA_DEG, FM_CN)
    cn_ref = jnp.interp(mach, A5_MACH, A5_CN)  # held at the ends: Mach < 1.3, Mach > 35.4
    cont = cn_ref * jnp.sin(jnp.radians(a)) / np.sin(np.radians(ALPHA_REF_DEG))
    return cont + (fm - cont) * bridge_weight(kn)


def moment_coefficient_ref(alpha, mach, kn):
    """C_m about the Fig. 7 point"""
    a = _alpha_deg(alpha)
    fm = jnp.interp(a, M7_ALPHA_DEG, CM36_FM)
    cont = jnp.interp(a, M7_ALPHA_DEG, CM36_CONT) * jnp.interp(mach, A5_MACH, CM_MACH_SCALE)
    return cont + (fm - cont) * bridge_weight(kn)


candidates = np.arange(0.0, 10000.0, 1.0)
pressures = np.asarray(A.pressure(candidates))
z_nominal = candidates[np.argmin(np.abs(pressures - P_MAIN_PA))]


def trip_pressure(temp_c: float, extra_m: float = 0.0) -> float:
    """baroswitch trip pressure at temp_c"""
    return float(A.pressure(z_nominal + np.interp(temp_c, BARO_TEMP_C, BARO_SHIFT_M) + extra_m))


P_TRIP_PA = trip_pressure(AVIONICS_TEMP_C)


# ---- sensors, ASSUMPTION: nothing published for these
# switches (what the sequencer reads) are read every tick
GSW_OFFSET_M = (0.0, 0.0, 0.0)  # g-switch position from the cg, body axes
BARO_TAU_S = 0.1  # baroswitch port lag
DEBOUNCE_N = 3  # reads open in a row = falling edge (15 ms at 200 Hz)
# logger: synthetic telemetry, the flight never reads it
ACCEL_HZ, PRES_HZ, TEMP_HZ = 200.0, 50.0, 10.0
ACCEL_HI_G, ACCEL_LO_G = 50.0, 16.0  # ranges; lo saturates through the peak
ACCEL_BIAS_G, ACCEL_SIGMA_G = 0.02, 0.01
PRES_SIGMA_PA, TEMP_SIGMA_C = 5.0, 0.2
