"""US Standard Atmosphere 1976 + entry-day density + balloon winds"""


import pathlib

import numpy as np
import jax.numpy as jnp


R_GAS = 8.31432 / 0.0289644  # J/(kg K)
R0_GEOPOTENTIAL_M = 6_356_766.0
G0 = 9.80665 # m/s^2: standard gravity
GAMMA_AIR = 1.4
Z_TOP_LAYERS_M = 86_000.0


# below 86 km: seven layers
H_BASE = [0, 11_000, 20_000, 32_000, 47_000, 51_000, 71_000, 84_852]  # m, geopotential
LAPSE = [-0.0065, 0, 0.001, 0.0028, 0, -0.0028, -0.002] # K/m
P_BASE = [101_325.0]  # Pa at sea level
T_BASE = [288.15] # K at sea level

for i in range(7):
    dh = H_BASE[i+1] - H_BASE[i]
    T_top = T_BASE[i] + LAPSE[i] * dh
    p = P_BASE[i]
    if LAPSE[i] == 0:
        p *= np.exp(-G0 * dh / (R_GAS * T_BASE[i]))
    else:
        p *= (T_BASE[i] / T_top) ** (G0 / (R_GAS * LAPSE[i]))
    T_BASE.append(T_top)
    P_BASE.append(p)

P_BASE = np.array(P_BASE, dtype=float)
H_BASE = np.array(H_BASE, dtype=float)
LAPSE = np.array(LAPSE, dtype=float)
T_BASE = np.array(T_BASE, dtype=float)


# above 86 km: USSA 1976 Table I pp. 68-69 (NTRS 19770009539), typed by hand
_TABLE_PATH = pathlib.Path(__file__).parent.parent / "data" / "ussa1976_86_150km.csv"
Z_TABLE_M, T_TABLE, _, P_TABLE, RHO_TABLE = np.loadtxt(
    _TABLE_PATH, delimiter=",", skiprows=1, unpack=True)
# interpolate logs, they're nearly straight in height
LOG_P_TABLE = np.log(P_TABLE)
LOG_RHO_TABLE = np.log(RHO_TABLE)



_DAY_PATH = pathlib.Path(__file__).parent.parent / "data" / "msis_2006-01-15.csv"

Z_DAY_M, RHO_DAY, _, _ = np.loadtxt(_DAY_PATH, delimiter=",", skiprows=1, unpack=True)
LOG_RHO_DAY = np.log(RHO_DAY)

_DATA = pathlib.Path(__file__).parent.parent / "data"
# winds TOWARD east/north. primer: elodin#1096 table; ops_p6, gram_nominal: NTRS 20060028186 p. 6;
# slc_12z: Salt Lake City balloon after landing, for the reconstruction only (data/make_slc_winds.py)
WIND_TABLES = {
    name: np.loadtxt(_DATA / file, delimiter=",", skiprows=1, usecols=(0, 1, 2), unpack=True)
    for name, file in [
        ("primer", "balloon_winds_primer.csv"),
        ("ops_p6", "balloon_winds_ops_p6.csv"),
        ("gram_nominal", "gram_nominal_winds.csv"),
        ("slc_12z", "slc_winds_2006-01-15_12z.csv"),
    ]
}
WIND_TABLE = "ops_p6"  


def wind_en(h_msl):
    """wind toward east and north (m/s) at h_msl"""
    z, east, north = WIND_TABLES[WIND_TABLE]
    e = jnp.interp(h_msl, z, east)
    n = jnp.interp(h_msl, z, north)
    above = h_msl > z[-1]
    return jnp.where(above, 0.0, e), jnp.where(above, 0.0, n)

def geopotential(z):
    """geometric -> geopotential height"""
    return (R0_GEOPOTENTIAL_M * z) / (R0_GEOPOTENTIAL_M + z)


def _layers(z):
    """temperature and pressure from the layers, up to 86 km"""
    H = geopotential(jnp.minimum(z, Z_TOP_LAYERS_M))
    i = jnp.clip(jnp.searchsorted(H_BASE[:7], H, side="right") - 1, 0, 6)
    Hb = jnp.asarray(H_BASE)[i]
    Tb = jnp.asarray(T_BASE)[i]
    Pb = jnp.asarray(P_BASE)[i]
    L = jnp.asarray(LAPSE)[i]
    T = Tb + L * (H - Hb)
    p_iso = Pb * jnp.exp(-G0 * (H - Hb) / (R_GAS * Tb))
    L_safe = jnp.where(L == 0, 1.0, L)
    p_grad = Pb * (Tb / T) ** (G0 / (R_GAS * L_safe))
    P = jnp.where(L == 0, p_iso, p_grad)
    return T, P


def temperature(z):
    """air temperature (K)"""
    T_low, _ = _layers(z)
    T_high = jnp.interp(z, Z_TABLE_M, T_TABLE)
    return jnp.where(z > Z_TOP_LAYERS_M, T_high, T_low)


def pressure(z):
    """air pressure (Pa)"""
    _, P_low = _layers(z)
    P_high = jnp.exp(jnp.interp(z, Z_TABLE_M, LOG_P_TABLE))
    return jnp.where(z > Z_TOP_LAYERS_M, P_high, P_low)


def density(z):
    """air density (kg/m^3)"""
    T_low, P_low = _layers(z)
    rho_low = P_low / (R_GAS * T_low)
    rho_high = jnp.exp(jnp.interp(z, Z_TABLE_M, LOG_RHO_TABLE))
    return jnp.where(z > Z_TOP_LAYERS_M, rho_high, rho_low)


def density_day(z):
    """entry-day density from the MSIS profile"""
    return jnp.exp(jnp.interp(z, Z_DAY_M, LOG_RHO_DAY))


def sound_speed(z):
    """speed of sound (m/s)"""
    T_low, _ = _layers(z)
    return jnp.sqrt(GAMMA_AIR * R_GAS * T_low)
