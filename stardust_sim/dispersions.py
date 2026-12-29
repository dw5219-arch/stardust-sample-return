"""monte carlo dispersions: seed -> settings"""

import contextlib
import math
import pathlib

import numpy as np

from . import atmosphere as A
from . import vehicle as V

_DATA = pathlib.Path(__file__).parent.parent / "data"

_WIND_Z_M, _WIND_E_MPS, _WIND_N_MPS = np.loadtxt(
    _DATA / "gram_nominal_winds.csv", delimiter=",", skiprows=1, usecols=(0, 1, 2), unpack=True)
_SIG_Z_M, _SIG_E_MPS, _SIG_N_MPS = np.loadtxt(
    _DATA / "gram_wind_sigma.csv", delimiter=",", skiprows=1, usecols=(0, 1, 2), unpack=True)
if not np.array_equal(_WIND_Z_M, _SIG_Z_M):
    raise RuntimeError("gram csvs have different heights")
_DENS_Z_M, _DENS_SIGMA = np.loadtxt(
    _DATA / "gram_density_sigma.csv", delimiter=",", skiprows=1, usecols=(0, 1), unpack=True)


def _read_columns(path: pathlib.Path) -> dict[str, np.ndarray]:
    """csv -> {column: values}"""
    lines = [line for line in path.read_text().splitlines() if not line.startswith("#")]
    values = np.loadtxt(lines[1:], delimiter=",", ndmin=2)
    return {name: values[:, i] for i, name in enumerate(lines[0].split(","))}


_SCALES = _read_columns(_DATA / "gram80_density_scales.csv")

# dispersion table
CORRELATION_LENGTH_M = 5_000.0  # ASSUMPTION
DENSITY_MODELS = ("two_scale", "single")
DENSITY_MODEL = "two_scale"
SIGMA_FPA_DEG = 0.0017 / 3
SIGMA_BARO_M = 730.0 / 3
SIGMA_CA_FRAC = 0.03 / 3
# separation and mass properties: ops Table 2 (NTRS 20090004445 p. 7), 3 sigma / 3
SIGMA_POINTING_DEG = 0.56 / 3  # per axis
TIPOFF_HALF_DEG_S = 2.83  # per axis, uniform
SIGMA_ROLL_RAD_S = math.radians(12.0) / 3
SIGMA_CG_RADIAL_M = 0.254e-3 / 3  # ASSUMPTION: Table 2's one radial number applied per axis
SIGMA_CG_AXIAL_M = 0.254e-3 / 3
SIGMA_INERTIA_FRAC = (0.02 / 3, 0.05 / 3, 0.05 / 3)  # Ixx, Iyy, Izz
SIGMA_PRODUCT_KGM2 = 0.003 / 3
SIGMA_ABLATION_FRAC = 0.10 / 3  # Ref 5 Table 2, ablation mass 3 sigma
SIGMA_CMQ = 0.15 / 3  # Ref 5 Table 2, pitch/yaw damping 3 sigma, around our fitted nominal
# uniform: half widths (Table 2)
CDA_HALF_FRAC = 0.10  # drag area x (1 +- 0.10)
G_TRIP_HALF_FRAC = 0.10  # g-switch level x (1 +- 0.10)
TIMER_HALF_S = 0.05  # timers +- 0.05 s

# scalars, each drawn as a standard normal z
BASE_SCALARS = ("fpa", "cda_drogue", "cda_main", "baro", "g_trip", "drogue_timer", "main_timer", "ca")
ATTITUDE = ("pointing_x", "pointing_y", "tipoff_x", "tipoff_y")  # own stream so old seeds keep their weather
MASS = ("cg_y", "cg_z", "cg_axial", "ixx", "iyy", "izz", "ixy", "ixz", "iyz", "roll_rate")  # own stream too
DAMPING = ("cmq",)
ABLATION = ("ablation",)
SCALARS = BASE_SCALARS + ATTITUDE + MASS + DAMPING + ABLATION


DENSITY_TOP_M = 140_000.0
DENSITY_STEP_M = 500.0
DENSITY_FLOOR = 0.5
DENSITY_HEIGHTS_M = np.arange(0.0, DENSITY_TOP_M + 1e-9, DENSITY_STEP_M)
_F_LARGE = np.interp(DENSITY_HEIGHTS_M, _SCALES["alt_m"], _SCALES["f_large"])
_LEFF_SMALL_M = np.interp(DENSITY_HEIGHTS_M, _SCALES["alt_m"], _SCALES["leff_small_m"])
_LEFF_LARGE_M = np.interp(DENSITY_HEIGHTS_M, _SCALES["alt_m"], _SCALES["leff_large_m"])

CASES = ("pre_entry", "revised", "weakened")
WEAKENED_WIND_SCALE = 0.5  # ASSUMPTION

# nominals captured at import
_NOMINAL = {name: getattr(V, name) for name in
            ("CDA_DROGUE_M2", "CDA_MAIN_M2", "G_TRIP_G", "DROGUE_TIMER_S", "MAIN_TIMER_S",
             "INERTIA_KGM2", "INERTIA_OFF_DIAG_KGM2", "CG_OFFSET_M", "CG_FROM_NOSE_M", "SPIN_RAD_S", "CMQ",
             "ABLATION_MASS_KG")}
_NOMINAL_TEMP_C = V.AVIONICS_TEMP_C


def _uniform(z: float, half_width: float) -> float:
    """standard normal z -> uniform"""
    return half_width * math.erf(z / math.sqrt(2.0))  # = half_width * (2 Phi(z) - 1)


def _tilt(zx: float, zy: float, sigma: float) -> tuple[float, float]:
    """two normal components -> size, direction (deg)"""
    return sigma * math.hypot(zx, zy), math.degrees(math.atan2(zy, zx))


def _tilt_uniform(zx: float, zy: float, half_width: float) -> tuple[float, float]:
    """two uniform components -> size, direction (deg)"""
    x, y = _uniform(zx, half_width), _uniform(zy, half_width)
    return math.hypot(x, y), math.degrees(math.atan2(y, x))


UNIFORM = frozenset({"cda_drogue", "cda_main", "g_trip", "drogue_timer", "main_timer",
                     "tipoff_x", "tipoff_y"})  # the rest: Gaussian


def standardized(name: str, z: float) -> float:
    """perturbation in units of its own sigma"""
    return _uniform(z, math.sqrt(3.0)) if name in UNIFORM else z


def decorrelation(heights_m: np.ndarray, length_m) -> np.ndarray:
    """running integral of dh / L(h)"""
    rate = 1.0 / np.broadcast_to(np.asarray(length_m, dtype=float), np.shape(heights_m))
    return np.concatenate([[0.0], np.cumsum(np.diff(heights_m) * 0.5 * (rate[1:] + rate[:-1]))])


def gauss_markov(heights_m: np.ndarray, length_m, rng: np.random.Generator) -> np.ndarray:
    """correlated N(0,1) profile over height"""
    z = np.empty(len(heights_m))
    z[0] = rng.standard_normal()
    if np.ndim(length_m) == 0:
        rho = np.exp(-np.diff(heights_m) / length_m)
    else:
        rho = np.exp(-np.diff(decorrelation(heights_m, length_m)))
    eps = rng.standard_normal(len(heights_m) - 1)
    for k, r in enumerate(rho):
        z[k + 1] = r * z[k] + np.sqrt(1.0 - r * r) * eps[k]
    return z


def _check_model(model: str) -> None:
    if model not in DENSITY_MODELS:
        raise ValueError(f"density model must be one of {DENSITY_MODELS}, got {model!r}")


def density_z(rng: np.random.Generator, length_m: float = CORRELATION_LENGTH_M, model: str = DENSITY_MODEL,
              rng_large: np.random.Generator | None = None):
    """density z profile, single or two scale"""
    _check_model(model)
    heights = DENSITY_HEIGHTS_M
    if model == "single":
        return heights, gauss_markov(heights, length_m, rng)
    if rng_large is None:
        raise ValueError("two_scale needs rng_large")
    z_small = gauss_markov(heights, _LEFF_SMALL_M, rng)
    z_large = gauss_markov(heights, _LEFF_LARGE_M, rng_large)
    return heights, np.sqrt(_F_LARGE) * z_large + np.sqrt(1.0 - _F_LARGE) * z_small


def density_correlation(model: str = DENSITY_MODEL, length_m: float = CORRELATION_LENGTH_M):
    """theoretical correlation of density_z"""
    _check_model(model)
    heights = DENSITY_HEIGHTS_M

    def one(length):
        d = decorrelation(heights, length)
        return np.exp(-np.abs(d[:, None] - d[None, :]))

    if model == "single":
        return heights, one(length_m)
    a, b = np.sqrt(_F_LARGE), np.sqrt(1.0 - _F_LARGE)
    return heights, np.outer(a, a) * one(_LEFF_LARGE_M) + np.outer(b, b) * one(_LEFF_SMALL_M)


def density_factor(rng: np.random.Generator, length_m: float = CORRELATION_LENGTH_M, model: str = DENSITY_MODEL,
                   rng_large: np.random.Generator | None = None):
    """density multiplier profile"""
    heights, z = density_z(rng, length_m, model, rng_large)
    sigma = np.interp(heights, _DENS_Z_M, _DENS_SIGMA)  # np.interp holds the 80 km value above
    factor = np.maximum(1.0 + sigma * z, DENSITY_FLOOR)
    return heights, factor


def wind_table(rng: np.random.Generator, length_m: float = CORRELATION_LENGTH_M):
    """GRAM winds + random perturbation"""
    z_e = gauss_markov(_WIND_Z_M, length_m, rng)
    z_n = gauss_markov(_WIND_Z_M, length_m, rng)
    return _WIND_Z_M.copy(), _WIND_E_MPS + _SIG_E_MPS * z_e, _WIND_N_MPS + _SIG_N_MPS * z_n


def sample(seed: int, case: str, z: dict | None = None, length_m: float = CORRELATION_LENGTH_M,
           density_model: str = DENSITY_MODEL) -> dict:
    """one run's settings from a seed"""
    if case not in CASES:
        raise ValueError(f"case must be one of {CASES}")
    _check_model(density_model)
    rng = np.random.default_rng(seed)
    rng_large = np.random.default_rng([seed, 1]) if density_model == "two_scale" else None
    z_used = {name: float(rng.standard_normal()) for name in BASE_SCALARS}
    rng_att = np.random.default_rng([seed, 2])
    z_used.update({name: float(rng_att.standard_normal()) for name in ATTITUDE})
    rng_mass = np.random.default_rng([seed, 3])
    z_used.update({name: float(rng_mass.standard_normal()) for name in MASS})
    rng_damp = np.random.default_rng([seed, 4])
    z_used.update({name: float(rng_damp.standard_normal()) for name in DAMPING})
    rng_abl = np.random.default_rng([seed, 5])
    z_used.update({name: float(rng_abl.standard_normal()) for name in ABLATION})
    if z:
        unknown = set(z) - set(SCALARS)
        if unknown:
            raise ValueError(f"unknown scalar inputs {sorted(unknown)}; known: {SCALARS}")
        z_used.update({name: float(value) for name, value in z.items()})

    world = {
        "ENTRY_FPA_OFFSET_DEG": z_used["fpa"] * SIGMA_FPA_DEG,
        "DENSITY_FACTOR": density_factor(rng, length_m, density_model, rng_large),
        "USE_WINDS": True,
        "WIND_SCALE": WEAKENED_WIND_SCALE if case == "weakened" else 1.0,
    }
    vehicle = {
        "CDA_DROGUE_M2": _NOMINAL["CDA_DROGUE_M2"] * (1.0 + _uniform(z_used["cda_drogue"], CDA_HALF_FRAC)),
        "CDA_MAIN_M2": _NOMINAL["CDA_MAIN_M2"] * (1.0 + _uniform(z_used["cda_main"], CDA_HALF_FRAC)),
        "P_TRIP_PA": V.trip_pressure(_NOMINAL_TEMP_C, z_used["baro"] * SIGMA_BARO_M),
        "G_TRIP_G": _NOMINAL["G_TRIP_G"] * (1.0 + _uniform(z_used["g_trip"], G_TRIP_HALF_FRAC)),
        "DROGUE_TIMER_S": _NOMINAL["DROGUE_TIMER_S"] + _uniform(z_used["drogue_timer"], TIMER_HALF_S),
        "MAIN_TIMER_S": _NOMINAL["MAIN_TIMER_S"] + _uniform(z_used["main_timer"], TIMER_HALF_S),
        "CA_SCALE": 1.0 + z_used["ca"] * SIGMA_CA_FRAC,
    }
    vehicle["POINTING_ERROR_DEG"], vehicle["POINTING_PHASE_DEG"] = _tilt(
        z_used["pointing_x"], z_used["pointing_y"], SIGMA_POINTING_DEG)
    vehicle["TIPOFF_RATE_DEG_S"], vehicle["TIPOFF_PHASE_DEG"] = _tilt_uniform(
        z_used["tipoff_x"], z_used["tipoff_y"], TIPOFF_HALF_DEG_S)
    vehicle["INERTIA_KGM2"] = tuple(i * (1.0 + z_used[n] * s) for i, n, s in
                                    zip(_NOMINAL["INERTIA_KGM2"], ("ixx", "iyy", "izz"), SIGMA_INERTIA_FRAC))
    vehicle["INERTIA_OFF_DIAG_KGM2"] = tuple(p + z_used[n] * SIGMA_PRODUCT_KGM2 for p, n in
                                             zip(_NOMINAL["INERTIA_OFF_DIAG_KGM2"], ("ixy", "ixz", "iyz")))
    x0, y0, z0 = _NOMINAL["CG_OFFSET_M"]
    vehicle["CG_OFFSET_M"] = (x0, y0 + z_used["cg_y"] * SIGMA_CG_RADIAL_M, z0 + z_used["cg_z"] * SIGMA_CG_RADIAL_M)
    vehicle["CG_FROM_NOSE_M"] = _NOMINAL["CG_FROM_NOSE_M"] + z_used["cg_axial"] * SIGMA_CG_AXIAL_M
    vehicle["SPIN_RAD_S"] = _NOMINAL["SPIN_RAD_S"] + z_used["roll_rate"] * SIGMA_ROLL_RAD_S
    vehicle["CMQ"] = _NOMINAL["CMQ"] + z_used["cmq"] * SIGMA_CMQ
    vehicle["ABLATION_MASS_KG"] = _NOMINAL["ABLATION_MASS_KG"] * (1.0 + z_used["ablation"] * SIGMA_ABLATION_FRAC)
    if case == "pre_entry":
        table = wind_table(rng, length_m)
        atmosphere = {"WIND_TABLES": {**A.WIND_TABLES, "mc": table}, "WIND_TABLE": "mc"}
    else:
        atmosphere = {"WIND_TABLE": "ops_p6"}
    return {"world": world, "vehicle": vehicle, "atmosphere": atmosphere, "z": z_used}


@contextlib.contextmanager
def _override(module, values: dict):
    old = {k: getattr(module, k) for k in values}  # fails loudly on a misspelled name
    for k, v in values.items():
        setattr(module, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(module, k, v)


@contextlib.contextmanager
def applied(settings: dict):
    """apply a sample in a with block"""
    from . import world as W

    with (_override(W, settings.get("world", {})), _override(V, settings.get("vehicle", {})),
          _override(A, settings.get("atmosphere", {}))):
        yield
