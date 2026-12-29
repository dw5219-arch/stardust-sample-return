"""self-check, checks 1-25

    uv run python -m stardust_sim.check
"""

import pathlib

import elodin as el
import jax.numpy as jnp
import numpy as np

from .vehicle import (
    CA_ALT_M,
    CA_BY_ALT,
    CA_FREE_MOLECULAR,
    CA_HYPERSONIC,
    DROGUE_TIMER_S,
    INERTIA_KGM2,
    SPIN_RAD_S,
    G_TRIP_G,
    KN_CONTINUUM,
    KN_FREE_MOLECULAR,
    MAIN_TIMER_S,
    DEBOUNCE_N,
    P_TRIP_PA,
    AVIONICS_TEMP_C,
    BARO_TEMP_C,
    BARO_SHIFT_M,
    REF_AREA_M2,
)
from .world import (
    ARMED,
    CAUSE_BARO,
    CAUSE_BOTH,
    CAUSE_NONE,
    CAUSE_TIMER,
    DROGUE,
    ENTRY,
    ENTRY_FPA_DEG,
    ENTRY_SPEED_MPS,
    G0,
    GROUND_HZ,
    LANDED,
    MAIN,
    MU_EARTH,
    OMEGA_EARTH,
    R_EARTH,
    ENTRY_POS_M,
    ENTRY_UTC,
    WGS84_A_M,
    WGS84_B_M,
    geodetic,
    lat_lon,
    air_velocity,
    ground_velocity,
    WGS84_E2,
    gravity_accel,
    gravity_potential,
    GEOID_N_M,
    GROUND_ELLIPSOID_M,
    SIM_HZ,
    TIMING,
    air_density,
    chute,
    drag_coefficient,
    fill,
    knudsen,
    capsule_aero,
    transfer_moment,
    run,
)

from .atmosphere import (
    sound_speed,
    pressure as std_pressure,
    temperature,
    density,
    density_day,
)
SCALE_HEIGHT_M = 7200.0


def tag(ok):
    return "ok" if ok else "FAIL"

def check(t_end_s: float = 1500.0) -> None:
    df = run(t_end_s)

    def col(name: str) -> np.ndarray:
        return np.asarray(df[f"capsule.{name}"].to_list(), dtype=float)

    pos_all = col("world_pos")[:, 4:7]
    vel_all = col("world_vel")[:, 3:6]
    # ground and air relative velocities
    vel_ground_all = np.asarray(ground_velocity(pos_all, vel_all))
    vel_air_all = np.asarray(air_velocity(pos_all, vel_all))
    spd_all = np.linalg.norm(vel_ground_all, axis=1)  # Check 7: still on the ground = 0 here
    phase_all = col("phase")
    clock_all = col("sim_time")
    alt_all = np.asarray(geodetic(pos_all)[0])  # above the WGS 84 ellipsoid, like the sim
    mass_all = col("inertia")[:, 6]  # falls as the heat shield ablates

    # split at touchdown
    on_ground = phase_all == LANDED
    if not on_ground.any():
        print(f"Never landed in {t_end_s:.0f} s, increase t_end_s")
        return
    k_land = int(np.argmax(on_ground))
    flight = slice(0, k_land)  # every row before touchdown

    # flight only; t for derivatives, clock for comparing with t_fall / deploy_time
    pos, vel = pos_all[flight], vel_all[flight]
    t = np.arange(k_land) / SIM_HZ
    clock = clock_all[flight]
    phase = phase_all[flight]
    t_fall, t_deploy = col("t_fall")[flight], col("deploy_time")[flight]
    main_cause = col("main_cause")[flight]
    decel, pres = col("decel_g")[flight], col("p_port")[flight]  # p_port: what the baroswitch feels
    r = np.linalg.norm(pos, axis=1)  # distance from Earth's center, every row
    v = np.linalg.norm(vel_air_all[flight], axis=1)  # speed through the air, every row
    v_ground = np.linalg.norm(vel_ground_all[flight], axis=1)  # speed over the ground, every row
    alt = alt_all[flight]
    mass = mass_all[flight]

    print(f"{t_end_s:.0f} s at {SIM_HZ:.0f} Hz, touchdown at {clock_all[k_land]:.1f} s")

    w_r = np.cross(OMEGA_EARTH, pos)
    # energy in the rotating frame, should only fall
    E = v_ground**2/2 + np.asarray(gravity_potential(pos)) - 0.5*np.sum(w_r**2, axis=1)
    rises = np.diff(E) > 1e-9 * abs(E[0])
    if rises.any():
        print(f"check 1 FAIL: energy rose at {t[int(np.argmax(rises))]:.2f} s")
    else:
        print(f"check 1 ok energy {E[0] / 1e6:.1f} -> {E[-1] / 1e6:.1f} MJ/kg")

    # check 2: applied drag vs formula
    a_total = np.gradient(vel, t, axis=0)
    a_gravity = np.asarray(gravity_accel(pos))
    a_drag = np.linalg.norm(a_total - a_gravity, axis=1)
    rho = np.asarray(air_density(alt))
    cda = np.asarray(drag_coefficient(v, alt)) * REF_AREA_M2 + np.asarray(chute(phase, np.asarray(fill(clock, t_deploy))))
    a_expected = 0.5 * rho * v**2 * cda / mass
    # skip rows next to a phase change
    steady = np.zeros(len(phase), dtype=bool)
    steady[1:-1] = (phase[1:-1] == phase[:-2]) & (phase[1:-1] == phase[2:])
    err = np.where(steady, np.abs(a_drag - a_expected), 0.0)
    worst = err.max() / a_expected.max()
    print(f"check 2 {tag(worst < 0.01)} drag vs formula {worst:.3%} (limit 1%)")

    # check 3: peak decel vs allen-eggers
    i = int(np.argmax(np.where(phase < DROGUE, a_drag, 0.0)))
    s = np.sin(np.radians(abs(ENTRY_FPA_DEG)))
    a_ae = ENTRY_SPEED_MPS**2 * s / (2 * SCALE_HEIGHT_M * np.e)
    print(f"check 3 {tag(a_drag[i] / G0 < 40.0)} peak {a_drag[i] / G0:.1f} g at {alt[i] / 1e3:.1f} km "
          f"(limit 40, allen-eggers {a_ae / G0:.1f})")

    # check 4: drag balances weight at touchdown
    g_local = float(np.linalg.norm(gravity_accel(pos[-1])))
    v_term = np.sqrt(2 * mass[-1] * g_local / (rho[-1] * cda[-1]))
    off = v[-1] / v_term - 1
    print(f"check 4 {tag(abs(off) < 0.05)} touchdown {v[-1]:.2f} m/s vs terminal {v_term:.2f}")

    # check 5: sequencer
    seq = phase_all[: k_land + 1]
    changes = np.flatnonzero(np.diff(seq)) + 1
    steps = [(seq[k - 1], seq[k]) for k in changes]
    expected = [(ENTRY, ARMED), (ARMED, TIMING), (TIMING, DROGUE), (DROGUE, MAIN), (MAIN, LANDED)]
    in_order = steps == expected
    stays = bool(np.all(phase_all[k_land:] == LANDED))
    path = " -> ".join(f"{p:.0f}" for p in [seq[0], *(seq[k] for k in changes)])
    print(f"check 5 {tag(in_order and stays)} phases {path}")
    if not in_order:
        return
    k_arm, k_fall, k_drogue, k_main = (int(k) for k in changes[:4])
    tick = 1 / SIM_HZ
    k_peak = int(np.argmax(decel[:k_drogue]))

    j = int(np.argmax(decel > G_TRIP_G))
    print(f"  {tag(abs(k_arm - j) <= 1)} armed {clock[k_arm]:.2f} s")

    j = k_peak + int(np.argmax(decel[k_peak:] < G_TRIP_G)) + DEBOUNCE_N - 1  # open N reads in a row
    print(f"  {tag(abs(k_fall - j) <= 1 and k_fall > k_peak)} timer started {clock[k_fall]:.2f} s")

    gap = clock[k_drogue] - t_fall[k_drogue]
    print(f"  {tag(DROGUE_TIMER_S < gap <= DROGUE_TIMER_S + tick + 1e-9)} drogue {clock[k_drogue]:.2f} s, "
          f"{(alt[k_drogue] - GEOID_N_M) / 1e3:.2f} km MSL (real 137.9 s, 31.03 km)")
    mach = v[k_drogue] / float(sound_speed(alt[k_drogue] - GEOID_N_M))
    print(f"  {tag(1.2 < mach < 1.6)} drogue mach {mach:.2f} (1.2-1.6)")

    by_timer = MAIN_TIMER_S < clock[k_main] - clock[k_drogue] <= MAIN_TIMER_S + tick + 1e-9
    by_baro = pres[k_main - 1] <= P_TRIP_PA < pres[k_main]
    should_be = CAUSE_TIMER * by_timer + CAUSE_BARO * by_baro
    cause = main_cause[k_main]
    names = {0: "none", 1: "timer", 2: "baro", 3: "both"}
    print(f"  {tag(cause == should_be and cause != CAUSE_NONE)} main by {names[int(cause)]} {clock[k_main]:.2f} s, "
          f"{alt[k_main] - GEOID_N_M:.0f} m MSL (real 3428)")
    shift = float(np.interp(AVIONICS_TEMP_C, BARO_TEMP_C, BARO_SHIFT_M))
    # BET p. 2: +-730 m
    print(f"  {tag(abs(shift) <= 730.0)} baroswitch shift {shift:+.0f} m (limit 730)")

    rest = slice(k_land, None)
    rest_s = (len(alt_all) - k_land) / SIM_HZ
    if rest_s < 10:
        print(f"check 7 FAIL: only {rest_s:.1f} s on the ground")
    else:
        w_g = 2 * np.pi * GROUND_HZ
        sag = (MU_EARTH / R_EARTH**2) / w_g**2
        agl = alt_all - GROUND_ELLIPSOID_M
        lowest, final_alt, final_spd = agl[rest].min(), agl[-1], spd_all[-1]
        ok_rest = (-0.20 < lowest < 0) and abs(final_alt + sag) < 0.002 and final_spd < 0.01
        print(f"check 7 {tag(ok_rest)} sank {-lowest * 100:.1f} cm, rests at {-final_alt * 100:.2f} cm "
              f"(expect {sag * 100:.2f})")

    check_transition()
    check_atmosphere()
    check_ellipsoid(vel_ground_all)  # primer's speeds are Earth-fixed
    check_gravity()
    check_drogue_descent(alt - GEOID_N_M, clock, k_drogue, k_main)
    check_landing(pos_all[k_land], clock_all[k_land])
    check_spk_track()
    check_fpa_sensitivity()
    check_dispersions()
    check_gswitch_chatter()
    check_rigid_body(col("world_pos"), col("world_vel"))
    check_aero_moments(col("world_pos"), col("world_vel"), clock_all, k_peak, k_drogue)
    check_attitude()
    check_sequencer_branches()
    check_forecast_tags()
    check_sensors()
    check_ablation(col("ablated"), mass_all, clock_all, phase_all, alt_all, np.linalg.norm(vel_air_all, axis=1))
    check_radar_track()


def check_transition() -> None:
    """check 8: knudsen bridge vs DSMC (Table 1)"""
    speed = 12_600.0
    h = CA_ALT_M
    ca = np.asarray(drag_coefficient(speed, h))
    diff = (ca - CA_BY_ALT) / CA_BY_ALT

    
    grid = np.arange(0.0, 200e3, 10.0)
    log_kn = np.log10(np.asarray(knudsen(grid)))
    h_c = np.interp(np.log10(KN_CONTINUUM), log_kn, grid)
    h_fm = np.interp(np.log10(KN_FREE_MOLECULAR), log_kn, grid)

    below = float(drag_coefficient(speed, h_c - 1e3))
    above = float(drag_coefficient(speed, h_fm + 1e3))
    ends_ok = abs(below - CA_HYPERSONIC) < 1e-6 and abs(above - CA_FREE_MOLECULAR) < 1e-6

    print(f"check 8 {tag(np.all(np.abs(diff) < 0.05) and ends_ok)} C_A vs DSMC worst {np.abs(diff).max():.1%} (limit 5%)")


# USSA 1976 Table I values (z, T, P, rho)
_USSA76_ROWS = [
    (3_000.0, 268.659, 70_121.0, 0.90925),  # p. 55
    (7_000.0, 242.700, 41_105.0, 0.59002),  # p. 57
    (11_000.0, 216.774, 22_699.0, 0.36480),  # p. 59
    (27_000.0, 223.536, 1_879.9, 2.9298e-2),  # p. 63
    (38_000.0, 244.818, 377.13, 5.3666e-3),  # p. 65
    (60_000.0, 247.021, 21.958, 3.0968e-4),  # p. 67
]
SOUND_SL_MPS = 340.294  # Table II
P_100KM_PA = 0.032011  # Table I p. 68


def check_atmosphere() -> None:
    """check 9: atmosphere vs 1976 tables"""
    tol = 1e-4  # 0.01%
    worst = 0.0
    for z, T_pub, P_pub, rho_pub in _USSA76_ROWS:
        dT = float(temperature(z)) / T_pub - 1
        dP = float(std_pressure(z)) / P_pub - 1
        drho = float(density(z)) / rho_pub - 1
        worst = max(worst, abs(dT), abs(dP), abs(drho))
    print(f"check 9 {tag(worst < tol)} atmosphere vs 1976 tables worst {worst:.4%} (limit {tol:.2%})")

    a0 = float(sound_speed(0.0))
    print(f"  {tag(abs(a0 / SOUND_SL_MPS - 1) < tol)} sound speed {a0:.3f} m/s (table {SOUND_SL_MPS})")

    # no jump at 86 km
    p_jump = float(std_pressure(86_001.0)) / float(std_pressure(85_999.0)) - 1
    rho_jump = float(density(86_001.0)) / float(density(85_999.0)) - 1
    print(f"  {tag(abs(p_jump) < 1e-3 and abs(rho_jump) < 1e-3)} 86 km seam: P {p_jump:+.3%}, rho {rho_jump:+.3%}")

    p100 = float(std_pressure(100_000.0))
    print(f"  {tag(abs(p100 / P_100KM_PA - 1) < tol)} P at 100 km {p100:.6g} Pa (table {P_100KM_PA})")

    ratio80 = float(density_day(80_000.0)) / float(density(80_000.0))
    print(f"  {tag(0.6 < ratio80 < 0.9)} msis / 1976 density at 80 km {ratio80:.3f}")


# primer checkpoint table: t, h (km), earth-fixed speed (km/s), from the SPK
PRIMER_ENTRY_H_M = 134_442.61  # m: primer's ellipsoid height at entry
PRIMER_ENTRY_V_AIR_MPS = 12_450.706  # m/s: primer's rotating-frame speed at entry


def check_ellipsoid(vel_ground_all: np.ndarray) -> None:
    """check 10: WGS84 height at entry"""
    tests = [
        ((WGS84_A_M, 0.0, 0.0), 0.0),  # on the equator
        ((0.0, 0.0, WGS84_B_M), 0.0),  # North Pole
        ((0.0, WGS84_A_M + 1000.0, 0.0), 1000.0),  # 1 km above the equator
        ((0.0, 0.0, -WGS84_B_M - 5000.0), 5000.0),  # 5 km above the South Pole
    ]
    worst = max(abs(float(geodetic(np.array(r))[0]) - h) for r, h in tests)
    h0 = float(geodetic(ENTRY_POS_M)[0])
    v0 = float(np.linalg.norm(vel_ground_all[0]))
    ok_h = worst < 1e-3 and abs(h0 - PRIMER_ENTRY_H_M) < 20.0
    ok_v = abs(v0 - PRIMER_ENTRY_V_AIR_MPS) < 0.05
    print(f"check 10 {tag(ok_h and ok_v)} entry {h0 / 1e3:.3f} km, {v0:.3f} m/s "
          f"(primer {PRIMER_ENTRY_H_M / 1e3:.3f}, {PRIMER_ENTRY_V_AIR_MPS})")


# WGS84 normal gravity, NIMA TR8350.2 Table 3.4
GAMMA_EQUATOR = 9.7803253359  # m/s^2
GAMMA_POLE = 9.8321849378  # m/s^2


def check_gravity() -> None:
    """check 11: J2 gravity vs WGS84 normal gravity"""
    w = float(OMEGA_EARTH[2])
    g_eq = float(np.linalg.norm(gravity_accel(np.array([WGS84_A_M, 0.0, 0.0])))) - w**2 * WGS84_A_M
    g_po = float(np.linalg.norm(gravity_accel(np.array([0.0, 0.0, WGS84_B_M]))))
    d_eq, d_po = g_eq - GAMMA_EQUATOR, g_po - GAMMA_POLE
    print(f"check 11 {tag(abs(d_eq) < 2e-4 and abs(d_po) < 2e-4)} gravity off by {d_eq:+.5f} (equator), "
          f"{d_po:+.5f} m/s^2 (pole)")


# real flight: drogue 31.03 km MSL, main 331.3 s later at 3.428 km (BET p. 5-6)
REAL_DROGUE_MSL_M = 31_030.0
REAL_MAIN_MSL_M = 3_428.0
REAL_DROGUE_TO_MAIN_S = 331.3


def check_drogue_descent(h_msl: np.ndarray, clock: np.ndarray, k_drogue: int, k_main: int) -> None:
    """check 12: time under the drogue between the flight's two altitudes"""
    h_up, t_up = h_msl[k_drogue:k_main][::-1], clock[k_drogue:k_main][::-1]
    if h_up[0] < REAL_MAIN_MSL_M and REAL_DROGUE_MSL_M < h_up[-1]:
        band = float(np.interp(REAL_MAIN_MSL_M, h_up, t_up) - np.interp(REAL_DROGUE_MSL_M, h_up, t_up))
        off = band / REAL_DROGUE_TO_MAIN_S - 1
        print(f"check 12 {tag(abs(off) < 0.01)} drogue leg {REAL_DROGUE_MSL_M / 1e3:.2f} -> "
              f"{REAL_MAIN_MSL_M / 1e3:.3f} km in {band:.1f} s (flight {REAL_DROGUE_TO_MAIN_S})")
    else:
        print("check 12 FAIL: drogue leg doesn't cover the flight's altitudes")


# real landing (BET Fig. 3)
TARGET_LAT_DEG, TARGET_LON_DEG = 40.3167, 246.55 - 360.0
REAL_LAT_DEG, REAL_LON_DEG = 40.3683, 246.4776 - 360.0
PRIMER_MISS_KM, PRIMER_MISS_BEARING_DEG = 8.407, 313.0  # WGS 84 geodesic, target -> real landing
# our no-wind landing (2026-12-22), update if the no-wind physics changes
NO_WIND_LANDING_E_KM, NO_WIND_LANDING_N_KM = -9.93, 0.22


def east_north_km(lat_deg: float, lon_deg: float, lat0_deg: float, lon0_deg: float) -> tuple[float, float]:
    """km east and north of (lat0, lon0)"""
    phi = np.radians(lat0_deg)
    w = np.sqrt(1 - WGS84_E2 * np.sin(phi) ** 2)
    m_radius = WGS84_A_M * (1 - WGS84_E2) / w**3
    n_radius = WGS84_A_M / w
    north = m_radius * np.radians(lat_deg - lat0_deg) / 1e3
    east = n_radius * np.cos(phi) * np.radians(lon_deg - lon0_deg) / 1e3
    return float(east), float(north)


def lat_lon_from_east_north(east_km, north_km, lat0_deg: float, lon0_deg: float):
    """inverse of east_north_km"""
    phi = np.radians(lat0_deg)
    w = np.sqrt(1 - WGS84_E2 * np.sin(phi) ** 2)
    m_radius = WGS84_A_M * (1 - WGS84_E2) / w**3
    n_radius = WGS84_A_M / w
    lat = lat0_deg + np.degrees(np.asarray(north_km) * 1e3 / m_radius)
    lon = lon0_deg + np.degrees(np.asarray(east_km) * 1e3 / (n_radius * np.cos(phi)))
    return lat, lon


def check_landing(r_land: np.ndarray, t_land: float) -> None:
    """check 13: landing on the map"""
    lat, lon = (float(x) for x in lat_lon(np.asarray(r_land), t_land))

    e_r, n_r = east_north_km(REAL_LAT_DEG, REAL_LON_DEG, TARGET_LAT_DEG, TARGET_LON_DEG)
    d_r, b_r = np.hypot(e_r, n_r), np.degrees(np.arctan2(e_r, n_r)) % 360
    lat_back, lon_back = lat_lon_from_east_north(e_r, n_r, TARGET_LAT_DEG, TARGET_LON_DEG)
    round_trip = abs(lat_back - REAL_LAT_DEG) < 1e-9 and abs(lon_back - REAL_LON_DEG) < 1e-9
    ok = abs(d_r - PRIMER_MISS_KM) < 0.02 and abs(b_r - PRIMER_MISS_BEARING_DEG) < 0.2 and round_trip
    print(f"check 13 {tag(ok)} landed {lat:.4f} N {lon + 360:.4f} E; target -> real {d_r:.3f} km at {b_r:.1f} "
          f"(primer {PRIMER_MISS_KM} at {PRIMER_MISS_BEARING_DEG})")



# SPK ground track (no wind)
_SPK_TRACK_PATH = pathlib.Path(__file__).parent.parent / "data" / "spk_track.csv"
SPK_T0_SECONDS = 42.300
SPK_CLOCK_OFFSET_S = float(ENTRY_UTC.split(":")[-1]) - SPK_T0_SECONDS
SPK_CROSS_TRACK_LIMIT_KM = 0.5
SPK_HYPERSONIC_S = 65.0  # through peak heating and most of peak g, Mach ~20
SPK_LAG_LIMIT_S = 0.25
SPK_SPEED_TOL = 0.02  # the BET put drag within 0.83% of pre-entry


def check_spk_track(t_end_s: float = 500.0) -> None:
    """check 14: no-wind run vs SPK ground track"""
    from . import world as world_module

    saved = world_module.USE_WINDS
    world_module.USE_WINDS = False
    try:
        df = run(t_end_s)
    finally:
        world_module.USE_WINDS = saved

    def col(name: str) -> np.ndarray:
        return np.asarray(df[f"capsule.{name}"].to_list(), dtype=float)

    pos, clock = col("world_pos")[:, 4:7], col("sim_time")
    lat, lon = (np.asarray(x) for x in lat_lon(pos, clock))
    h = np.asarray(geodetic(pos)[0])
    t_spk_clock = clock + SPK_CLOCK_OFFSET_S  # our rows on the SPK's clock

    s_t, s_lat, s_lon, s_h, s_ve, s_vn = np.loadtxt(_SPK_TRACK_PATH, delimiter=",", skiprows=1, usecols=range(6), unpack=True)

    def split(d_e, d_n, ve, vn):
        speed = np.hypot(ve, vn)
        if speed < 1.0:
            return None
        he, hn = ve / speed, vn / speed
        return d_e * he + d_n * hn, d_e * hn - d_n * he

    by_time = []
    for ts in [40.0, 60.0, 90.0, 120.0, 137.9]:
        ours = [float(np.interp(ts, t_spk_clock, x)) for x in (lat, lon, h)]
        spk = [float(np.interp(ts, s_t, x)) for x in (s_lat, s_lon, s_h, s_ve, s_vn)]
        d_e, d_n = east_north_km(ours[0], ours[1], spk[0], spk[1])
        by_time.append((ts, ours[2] - spk[2], d_e, d_n, split(d_e, d_n, spk[3], spk[4])))
    worst_cross = max(abs(r[4][1]) for r in by_time if r[0] <= 137.9 and r[4] is not None)

    # every SPK second: when we reach its height, and how fast we're going there
    s_v = np.linalg.norm(np.loadtxt(_SPK_TRACK_PATH, delimiter=",", skiprows=1, usecols=(4, 5, 6)), axis=1)
    speed = np.linalg.norm(np.asarray(ground_velocity(pos, col("world_vel")[:, 3:6])), axis=1)
    lag = np.interp(-s_h, -h, t_spk_clock) - s_t  # height only falls in this run
    dv = np.interp(-s_h, -h, speed) / s_v - 1
    k_drogue = int(np.argmax(col("phase") >= DROGUE))
    hot = s_t <= SPK_HYPERSONIC_S
    late = ~hot & (s_t <= t_spk_clock[k_drogue])
    ok_hot = np.abs(lag[hot]).max() < SPK_LAG_LIMIT_S and np.abs(dv[hot]).max() < SPK_SPEED_TOL
    print(f"check 14 {tag(worst_cross < SPK_CROSS_TRACK_LIMIT_KM and ok_hot)} no-wind run vs SPK, "
          f"{int(s_t[-1]) + 1} points a second")
    print(f"  {tag(worst_cross < SPK_CROSS_TRACK_LIMIT_KM)} cross-track {worst_cross:.3f} km "
          f"(limit {SPK_CROSS_TRACK_LIMIT_KM})")
    print(f"  {tag(ok_hot)} 0-{SPK_HYPERSONIC_S:.0f} s at the SPK's heights: lag {np.abs(lag[hot]).max():.2f} s, "
          f"speed {np.abs(dv[hot]).max():.2%} (limits {SPK_LAG_LIMIT_S} s, {SPK_SPEED_TOL:.0%})")
    i = int(np.argmax(np.where(late, -dv, -np.inf)))
    print(f"  {SPK_HYPERSONIC_S:.0f} s-drogue, not graded: lag {lag[late][-1]:+.2f} s by the drogue, "
          f"speed down to {dv[i]:+.1%} at {s_h[i] / 1e3:.1f} km (known gap)")



FPA_LINEAR_TOL = 0.02


def check_fpa_sensitivity(steps_deg: tuple[float, ...] = (0.01, 0.05), t_end_s: float = 950.0) -> None:
    """check 15: landing shift per degree of entry angle"""
    from . import world as world_module

    def landing(offset_deg: float) -> tuple[float, float]:
        saved = world_module.USE_WINDS, world_module.ENTRY_FPA_OFFSET_DEG
        world_module.USE_WINDS, world_module.ENTRY_FPA_OFFSET_DEG = False, offset_deg
        try:
            df = run(t_end_s)
        finally:
            world_module.USE_WINDS, world_module.ENTRY_FPA_OFFSET_DEG = saved
        phase = np.asarray(df["capsule.phase"].to_list(), dtype=float)
        if not (phase == LANDED).any():
            raise RuntimeError(f"Check 15: no landing in {t_end_s:.0f} s at offset {offset_deg:+} deg")
        k = int(np.argmax(phase == LANDED))
        r = np.asarray(df["capsule.world_pos"].to_list(), dtype=float)[k, 4:7]
        t = float(np.asarray(df["capsule.sim_time"].to_list(), dtype=float)[k])
        lat, lon = (float(x) for x in lat_lon(r, t))
        return east_north_km(lat, lon, TARGET_LAT_DEG, TARGET_LON_DEG)

    results = []
    for step in steps_deg:
        (e_p, n_p), (e_m, n_m) = landing(+step), landing(-step)
        de, dn = e_p - e_m, n_p - n_m
        results.append((step, np.hypot(de, dn) / (2 * step), np.degrees(np.arctan2(de, dn)) % 360))
    s, heading = results[0][1], results[0][2]
    linear = all(abs(sv / s - 1) <= FPA_LINEAR_TOL for _, sv, _ in results)
    ok = linear and all(60.0 <= hd <= 140.0 for _, _, hd in results)
    print(f"check 15 {tag(ok)} {s:.0f} km per degree of FPA toward {heading:.0f} deg, "
          + " / ".join(f"{sv:.1f}" for _, sv, _ in results) + " at the two step sizes")



def check_dispersions(n_profiles: int = 2000, t_end_s: float = 950.0) -> None:
    """check 16: dispersion generator"""
    from . import dispersions as D

    rng = np.random.default_rng(12345)
    heights = np.arange(0.0, D.DENSITY_TOP_M + 1e-9, D.DENSITY_STEP_M)
    z = np.array([D.gauss_markov(heights, D.CORRELATION_LENGTH_M, rng) for _ in range(n_profiles)])
    worst_mean = float(np.abs(z.mean(axis=0)).max())
    worst_std = float(np.abs(z.std(axis=0) - 1.0).max())
    lag = int(round(D.CORRELATION_LENGTH_M / D.DENSITY_STEP_M))
    corr = float(np.mean([np.corrcoef(z[:, k], z[:, k + lag])[0, 1] for k in range(len(heights) - lag)]))
    target = float(np.exp(-1.0))
    tol_mean, tol_std = 5 / np.sqrt(n_profiles), 5 / np.sqrt(2 * n_profiles)
    tol_corr = 5 * (1 - target**2) / np.sqrt(n_profiles)
    ok_gen = worst_mean < tol_mean and worst_std < tol_std and abs(corr - target) < tol_corr

    def landing(settings: dict) -> tuple[float, float]:
        with D.applied(settings):
            df = run(t_end_s)
        phase = np.asarray(df["capsule.phase"].to_list(), dtype=float)
        k = int(np.argmax(phase == LANDED))
        r = np.asarray(df["capsule.world_pos"].to_list(), dtype=float)[k, 4:7]
        t = float(np.asarray(df["capsule.sim_time"].to_list(), dtype=float)[k])
        lat, lon = (float(x) for x in lat_lon(r, t))
        return east_north_km(lat, lon, TARGET_LAT_DEG, TARGET_LON_DEG)

    plain = landing({"atmosphere": {"WIND_TABLE": "gram_nominal"}})
    from . import atmosphere as A
    zero = landing({
        "world": {"DENSITY_FACTOR": (heights, np.ones_like(heights))},
        "atmosphere": {"WIND_TABLES": {**A.WIND_TABLES, "mc": A.WIND_TABLES["gram_nominal"]}, "WIND_TABLE": "mc"},
    })
    moved_m = 1000.0 * float(np.hypot(zero[0] - plain[0], zero[1] - plain[1]))

    a, b = D.sample(7, "pre_entry"), D.sample(7, "pre_entry")
    same = (a["z"] == b["z"]
            and np.array_equal(a["world"]["DENSITY_FACTOR"][1], b["world"]["DENSITY_FACTOR"][1])
            and np.array_equal(a["atmosphere"]["WIND_TABLES"]["mc"][1], b["atmosphere"]["WIND_TABLES"]["mc"][1]))

    # 4. uniform conversion: mean 0, var 1/3
    n_u = 100_000
    u = np.array([D._uniform(z_k, 1.0) for z_k in rng.standard_normal(n_u)])
    tol_u_mean, tol_u_var = 5 * np.sqrt(1 / 3 / n_u), 5 * np.sqrt(4 / 45 / n_u)
    ok_uniform = (np.abs(u).max() <= 1.0 and abs(u.mean()) < tol_u_mean
                  and abs(u.var() - 1 / 3) < tol_u_var)

    h2, z2 = None, []
    for k in range(n_profiles):
        h2, zk = D.density_z(np.random.default_rng([99, k]), model="two_scale",
                             rng_large=np.random.default_rng([99, k, 1]))
        z2.append(zk)
    z2 = np.array(z2)
    _, r_theory = D.density_correlation("two_scale")
    worst_mean2 = float(np.abs(z2.mean(axis=0)).max())
    worst_std2 = float(np.abs(z2.std(axis=0) - 1.0).max())
    k_of = {hk: int(round(hk * 1e3 / D.DENSITY_STEP_M)) for hk in range(0, 141)}
    pairs = [(h_lo, h_lo + lag) for h_lo in (30, 40, 50, 60, 70) for lag in (2, 5, 10, 20)]
    worst_corr_err, corr_ok = 0.0, True
    for h_lo, h_hi in pairs:
        i, j = k_of[h_lo], k_of[h_hi]
        emp, th = float(np.corrcoef(z2[:, i], z2[:, j])[0, 1]), float(r_theory[i, j])
        err = abs(emp - th)
        worst_corr_err = max(worst_corr_err, err)
        corr_ok &= err < 5 * (1 - th**2) / np.sqrt(n_profiles)
    band = (h2 >= 30e3) & (h2 <= 70e3)
    band_emp = float(z2[:, band].mean(axis=1).std())
    band_th = float(np.sqrt(r_theory[np.ix_(band, band)].mean()))
    tol_band = 5 * band_th / np.sqrt(2 * n_profiles)
    ok_two = (worst_mean2 < tol_mean and worst_std2 < tol_std and corr_ok and abs(band_emp - band_th) < tol_band)

    # 6. seed pairing
    seed = 7
    raw = np.random.default_rng(seed)
    raw_z = [float(raw.standard_normal()) for _ in D.BASE_SCALARS]
    raw_heights = np.arange(0.0, D.DENSITY_TOP_M + 1e-9, D.DENSITY_STEP_M)
    raw_sigma = np.interp(raw_heights, D._DENS_Z_M, D._DENS_SIGMA)
    raw_factor = np.maximum(1.0 + raw_sigma * D.gauss_markov(raw_heights, D.CORRELATION_LENGTH_M, raw), D.DENSITY_FLOOR)
    single, two = D.sample(seed, "pre_entry", density_model="single"), D.sample(seed, "pre_entry", density_model="two_scale")
    single_same = ([single["z"][name] for name in D.BASE_SCALARS] == raw_z
                   and np.array_equal(single["world"]["DENSITY_FACTOR"][1], raw_factor))
    shared = (single["z"] == two["z"]
              and np.array_equal(single["atmosphere"]["WIND_TABLES"]["mc"][1], two["atmosphere"]["WIND_TABLES"]["mc"][1])
              and np.array_equal(single["atmosphere"]["WIND_TABLES"]["mc"][2], two["atmosphere"]["WIND_TABLES"]["mc"][2])
              and not np.array_equal(single["world"]["DENSITY_FACTOR"][1], two["world"]["DENSITY_FACTOR"][1]))

    # 7. attitude draws: z = 0 nominal, rayleigh sizes, even directions
    zero_att = D.sample(seed, "pre_entry", dict.fromkeys(D.ATTITUDE, 0.0))["vehicle"]
    ok_zero = zero_att["POINTING_ERROR_DEG"] == 0.0 and zero_att["TIPOFF_RATE_DEG_S"] == 0.0
    n_att, sig = 20_000, D.SIGMA_POINTING_DEG
    tilts = np.array([D._tilt(x, y, sig) for x, y in np.random.default_rng(99).standard_normal((n_att, 2))])
    size_mean, size_p99 = float(tilts[:, 0].mean()), float(np.quantile(tilts[:, 0], 0.99))
    mean_th, p99_th = sig * np.sqrt(np.pi / 2), sig * np.sqrt(-2 * np.log(0.01))
    bias = float(abs(np.exp(1j * np.radians(tilts[:, 1])).mean()))
    ok_stats = (abs(size_mean - mean_th) < 5 * sig * np.sqrt((4 - np.pi) / 2 / n_att)
                and abs(size_p99 / p99_th - 1) < 0.02 and bias < 5 / np.sqrt(2 * n_att))
    v = D.sample(seed, "pre_entry", {"pointing_x": 3.0, "pointing_y": 4.0, "tipoff_x": -1.0, "tipoff_y": 0.0})["vehicle"]
    ok_set = (np.isclose(v["POINTING_ERROR_DEG"], 5 * sig) and np.isclose(v["POINTING_PHASE_DEG"], np.degrees(np.arctan2(4, 3)))
              and np.isclose(v["TIPOFF_RATE_DEG_S"], abs(D._uniform(-1.0, D.TIPOFF_HALF_DEG_S)))
              and np.isclose(v["TIPOFF_PHASE_DEG"], 180.0))
    ok_att = ok_zero and ok_stats and ok_set

    # 8. mass properties: z = 0 is the nominal exactly, z = 1 moves each by one sigma
    from . import vehicle as V
    mass_names = ("INERTIA_KGM2", "INERTIA_OFF_DIAG_KGM2", "CG_OFFSET_M", "CG_FROM_NOSE_M", "SPIN_RAD_S")
    zero_m = D.sample(seed, "pre_entry", dict.fromkeys(D.MASS, 0.0))["vehicle"]
    one_m = D.sample(seed, "pre_entry", dict.fromkeys(D.MASS, 1.0))["vehicle"]
    ok_mass = (all(zero_m[k] == getattr(V, k) for k in mass_names)
               and np.allclose(one_m["INERTIA_KGM2"], np.multiply(V.INERTIA_KGM2, 1 + np.array(D.SIGMA_INERTIA_FRAC)))
               and np.allclose(one_m["INERTIA_OFF_DIAG_KGM2"], np.add(V.INERTIA_OFF_DIAG_KGM2, D.SIGMA_PRODUCT_KGM2))
               and np.allclose(np.subtract(one_m["CG_OFFSET_M"], V.CG_OFFSET_M), [0.0, D.SIGMA_CG_RADIAL_M, D.SIGMA_CG_RADIAL_M])
               and np.isclose(one_m["CG_FROM_NOSE_M"] - V.CG_FROM_NOSE_M, D.SIGMA_CG_AXIAL_M)
               and np.isclose(one_m["SPIN_RAD_S"] - V.SPIN_RAD_S, np.radians(4.0)))

    # 9. damping: z = 0 is the fitted nominal, z = 1 adds one sigma, drawn from its own stream
    zero_d = D.sample(seed, "pre_entry", {"cmq": 0.0})["vehicle"]["CMQ"]
    one_d = D.sample(seed, "pre_entry", {"cmq": 1.0})["vehicle"]["CMQ"]
    drawn = D.sample(seed, "pre_entry")
    own = drawn["z"]["cmq"] == float(np.random.default_rng([seed, 4]).standard_normal())
    ok_damp = (zero_d == V.CMQ and np.isclose(one_d, V.CMQ + D.SIGMA_CMQ) and own
               and np.isclose(drawn["vehicle"]["CMQ"], V.CMQ + drawn["z"]["cmq"] * D.SIGMA_CMQ))

    # 10. ablation mass: z = 0 is the CT total, z = 1 adds Ref 5's 10% / 3
    zero_a = D.sample(seed, "pre_entry", {"ablation": 0.0})["vehicle"]["ABLATION_MASS_KG"]
    one_a = D.sample(seed, "pre_entry", {"ablation": 1.0})["vehicle"]["ABLATION_MASS_KG"]
    own_a = drawn["z"]["ablation"] == float(np.random.default_rng([seed, 5]).standard_normal())
    ok_abl = zero_a == V.ABLATION_MASS_KG and np.isclose(one_a / V.ABLATION_MASS_KG - 1, D.SIGMA_ABLATION_FRAC) and own_a

    ok = (ok_gen and moved_m < 1.0 and same and ok_uniform and ok_two and single_same and shared and ok_att and ok_mass
          and ok_damp and ok_abl)
    print(f"check 16 {tag(ok)} dispersions")
    print(f"  {tag(ok_gen)} gauss-markov: |mean| {worst_mean:.3f}, |std-1| {worst_std:.3f}, corr {corr:.3f} "
          f"(expect {target:.3f})")
    print(f"  {tag(moved_m < 1.0 and same)} zero perturbation moves {moved_m:.3f} m")
    print(f"  {tag(ok_uniform)} uniform: mean {u.mean():+.4f}, var {u.var():.4f} (expect {1 / 3:.4f})")
    print(f"  {tag(ok_two)} two scale: corr error {worst_corr_err:.3f}, band std {band_emp:.3f} (theory {band_th:.3f})")
    print(f"  {tag(single_same and shared)} seed pairing")
    print(f"  {tag(ok_att)} attitude: tilt mean {size_mean:.3f} (theory {mean_th:.3f}), 99% {size_p99:.3f} "
          f"(theory {p99_th:.3f}), direction bias {bias:.3f}")
    print(f"  {tag(ok_mass)} mass properties: z = 0 nominal, z = 1 one sigma (roll 4 deg/s)")
    print(f"  {tag(ok_damp)} damping: z = 0 gives {zero_d:+.3f}, z = 1 gives {one_d:+.3f} (sigma {D.SIGMA_CMQ:.3f})")
    print(f"  {tag(ok_abl)} ablation: z = 0 gives {zero_a:.3f} kg, z = 1 gives {one_a:.3f} kg")


# check 17 case: run_0000488 of the first pre_entry campaign (drogue fired at ~60 km)
CHATTER_PROFILE_SEED = 343398028
CHATTER_Z = {
    "fpa": -1.010781699034445,
    "cda_drogue": -0.29667038333065865,
    "cda_main": 0.744712176312267,
    "baro": 1.420151747862209,
    "g_trip": 0.39707492271152195,
    "drogue_timer": -1.033600178353998,
    "main_timer": -0.7431944850580686,
    "ca": 0.2511819551949739,
}
CHATTER_DROGUE_MAX_M = 40_000.0


def check_gswitch_chatter(t_end_s: float = 200.0) -> None:
    """check 17: g-switch chatter regression"""
    from . import dispersions as D

    # single scale density, that's what it was found with
    settings = D.sample(CHATTER_PROFILE_SEED, "pre_entry", {**CHATTER_Z, **dict.fromkeys(D.ATTITUDE + D.MASS + D.DAMPING + D.ABLATION, 0.0)},
                        density_model="single")

    def drogue(min_armed_s: float | None) -> tuple[float, float, float] | None:
        """drogue height, time, seconds armed"""
        vehicle = dict(settings["vehicle"])
        if min_armed_s is not None:
            vehicle["MIN_ARMED_S"] = min_armed_s
        with D.applied({**settings, "vehicle": vehicle}):
            df = run(t_end_s)

        def col(name: str) -> np.ndarray:
            return np.asarray(df[f"capsule.{name}"].to_list(), dtype=float)

        phase = col("phase").ravel()
        if not (phase >= DROGUE).any():
            return None
        k = int(np.argmax(phase >= DROGUE))
        h_msl = float(geodetic(col("world_pos")[k, 4:7])[0]) - GEOID_N_M
        armed_for = float(col("t_fall").ravel()[k] - col("t_armed").ravel()[k])
        return h_msl / 1e3, float(col("sim_time").ravel()[k]), armed_for

    fixed, old = drogue(None), drogue(0.0)
    fixed_ok = fixed is not None and fixed[0] * 1e3 < CHATTER_DROGUE_MAX_M
    reproduces = old is not None and old[0] * 1e3 > CHATTER_DROGUE_MAX_M
    ok = fixed_ok and reproduces

    def show(event) -> str:
        return "none" if event is None else f"{event[0]:.1f} km"

    print(f"check 17 {tag(ok)} chatter case: drogue {show(fixed)}, without MIN_ARMED_S {show(old)}"
          + ("" if reproduces else " (case is stale)"))


# check 18
# elodin: world_pos = [qx, qy, qz, qw, x, y, z], world_vel angular part is in world axes
SPIN_TEST_S = 60.0
TUMBLE_TEST_S = 120.0
NUDGE_RAD_S = 0.01
WOBBLE_LIMIT_DEG = 2.0


def rotation_matrix(q: np.ndarray) -> np.ndarray:
    """body to world rotation from [qx, qy, qz, qw]"""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=-1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=-1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1),
    ], axis=-2)


def angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """angle between vectors (rad)"""
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1))


def free_spin(inertia, omega_world, t_end_s: float, off_diag=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """torque-free body, returns R, omega, t"""
    w = el.World()
    w.spawn([el.Body(
        world_pos=el.SpatialTransform(angular=el.Quaternion.identity(), linear=jnp.zeros(3)),
        world_vel=el.SpatialMotion(angular=jnp.asarray(omega_world, dtype=float), linear=jnp.zeros(3)),
        inertia=el.SpatialInertia(1.0, jnp.asarray(inertia, dtype=float), jnp.asarray(off_diag, dtype=float)),
    )], name="body")
    ticks = int(round(t_end_s * SIM_HZ))
    ex = w.build(el.six_dof(integrator=el.Integrator.Rk4), simulation_rate=SIM_HZ, max_ticks=ticks)
    ex.run(ticks)
    h = ex.history(["body.world_pos", "body.world_vel"])
    wp = np.asarray(h["body.world_pos"].to_list(), dtype=float)
    wv = np.asarray(h["body.world_vel"].to_list(), dtype=float)
    return rotation_matrix(wp[:, :4]), wv[:, :3], np.arange(len(wp)) / SIM_HZ


def check_rigid_body(world_pos: np.ndarray, world_vel: np.ndarray) -> None:
    """check 18: rotation vs Euler's equations, starting attitude"""
    I = np.asarray(INERTIA_KGM2, dtype=float)
    p = SPIN_RAD_S
    results = []

    # a.
    R, w_w, _ = free_spin(I, [p, 0.05, 0.0], SPIN_TEST_S)
    L = np.einsum("nij,j,nkj,nk->ni", R, I, R, w_w)  # R diag(I) R^T w, row by row
    drift_L = np.max(np.linalg.norm(L - L[0], axis=1)) / np.linalg.norm(L[0])
    ortho = np.max(np.abs(np.einsum("nji,njk->nik", R, R) - np.eye(3)))
    ok_a = drift_L < 1e-6 and ortho < 1e-6
    results.append(ok_a)

    # b.
    I_t = 0.5 * (I[1] + I[2])
    I_sym = np.array([I[0], I_t, I_t])
    R, w_w, t = free_spin(I_sym, [p, NUDGE_RAD_S, 0.0], SPIN_TEST_S)
    w_b = np.einsum("nji,nj->ni", R, w_w)  # body axes: R^T w
    lam_expect = (I_sym[0] - I_t) / I_t * np.mean(w_b[:, 0])
    phi = np.unwrap(np.arctan2(w_b[:, 2], w_b[:, 1]))
    lam = np.polyfit(t, phi, 1)[0]
    L_w = np.einsum("nij,j,nkj,nk->ni", R, I_sym, R, w_w)[0]
    cone_expect = np.linalg.norm(L_w) / I_t
    l_hat = L_w / np.linalg.norm(L_w)
    nose = R[:, :, 0]
    e1 = np.cross(l_hat, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(l_hat, e1)
    psi = np.unwrap(np.arctan2(nose @ e2, nose @ e1))
    cone = np.polyfit(t, psi, 1)[0]
    err_lam = lam / lam_expect - 1
    err_cone = cone / cone_expect - 1
    ok_b = abs(err_lam) < 0.005 and abs(err_cone) < 0.005
    results.append(ok_b)

    # c.
    R_mid, w_mid, t_mid = free_spin(I, [NUDGE_RAD_S, p, NUDGE_RAD_S], TUMBLE_TEST_S)
    wy_body = np.einsum("nji,nj->ni", R_mid, w_mid)[:, 1]
    flipped = bool((wy_body < 0).any())
    t_flip = float(t_mid[np.argmax(wy_body < 0)]) if flipped else float("nan")
    R_big, _, _ = free_spin(I, [p, NUDGE_RAD_S, NUDGE_RAD_S], TUMBLE_TEST_S)
    wobble_deg = float(np.degrees(np.max(angle_between(R_big[:, :, 0], R_big[0, :, 0]))))
    wobble_expect = 2 * np.degrees(np.arctan(0.5 * (I[1] + I[2]) * np.hypot(NUDGE_RAD_S, NUDGE_RAD_S) / (I[0] * p)))
    ok_c = flipped and wobble_deg < WOBBLE_LIMIT_DEG
    results.append(ok_c)

    # d.
    R_cap = rotation_matrix(world_pos[:, :4])
    nose_cap = R_cap[:, :, 0]
    u_air = np.asarray(air_velocity(world_pos[:, 4:7], world_vel[:, 3:6]))
    u_air = u_air / np.linalg.norm(u_air, axis=1, keepdims=True)
    off_rad = float(angle_between(nose_cap[0], u_air[0]))
    w0 = world_vel[0, :3]
    spin_about_nose = float(w0 @ nose_cap[0])
    sideways = float(np.linalg.norm(w0 - spin_about_nose * nose_cap[0]))
    ok_d = off_rad < 1e-6 and abs(spin_about_nose / p - 1) < 1e-9 and sideways < 1e-9
    results.append(ok_d)

    print(f"check 18 {tag(all(results))} rigid body")
    print(f"  {tag(ok_a)} a. L drift {drift_L:.1e}")
    print(f"  {tag(ok_b)} b. nutation {lam:.4f} rad/s (euler {lam_expect:.4f}), coning {cone:.4f} (|L|/I_t {cone_expect:.4f})")
    print(f"  {tag(ok_c)} c. middle axis " + (f"flipped at {t_flip:.0f} s" if flipped else "didn't flip")
          + f", big axis wobble {wobble_deg:.2f} deg (expect ~{wobble_expect:.2f})")
    print(f"  {tag(ok_d)} d. entry nose {np.degrees(off_rad):.1e} deg off the flow, spin {spin_about_nose:.4f} rad/s")


# check 19
PITCH_RIG_H_M = 50_000.0
PITCH_RIG_V_MPS = 5_000.0
SPIN_RIG_H_M = 60_000.0
SPIN_RIG_TARGET = 4.0
FM_RIG_H_M = 140_000.0
RIG_ALPHA0_DEG = 1.0         # deg: starting tilt in the rigs
REFINED_HZ = 2 * SIM_HZ      # Hz: the time-step comparison
ALPHA_STEP_TOL_DEG = 1.0  # 100 Hz drifts ~0.5 deg by the drogue (RK4, converges 16x per halving)


def cm_about_cg(alpha, mach, kn):
    """C_m moved to the cg"""
    from . import vehicle as V
    shift = V.CG_FROM_NOSE_M / V.DIAMETER_M - V.CM_REF_X_D
    return V.moment_coefficient_ref(alpha, mach, kn) + shift * V.normal_coefficient(alpha, mach, kn)


def aero_rig(inertia, alpha0_deg: float, spin: float, speed: float, h: float, t_end_s: float,
             cg_offset=(0.0, 0.0, 0.0)):
    """capsule held in a steady flow, aero torque only, no damping (the rigs test the static moment)"""
    from . import vehicle as V
    v_air = jnp.array([speed, 0.0, 0.0])
    offset = jnp.asarray(cg_offset, dtype=float)

    @el.map
    def air_torque(f: el.Force, p: el.WorldPos, v: el.WorldVel) -> el.Force:
        nose = p.angular() @ jnp.array([1.0, 0.0, 0.0])
        _, torque, _ = capsule_aero(nose, v.angular(), v_air, h, p.angular() @ offset)
        return f + el.SpatialForce(torque=torque)

    a0 = np.radians(alpha0_deg)
    nose0 = np.array([np.cos(a0), np.sin(a0), 0.0])
    w = el.World()
    w.spawn([el.Body(
        world_pos=el.SpatialTransform(angular=el.Quaternion.from_axis_angle(jnp.array([0.0, 0.0, 1.0]), a0),
                                      linear=jnp.zeros(3)),
        world_vel=el.SpatialMotion(angular=jnp.asarray(spin * nose0), linear=jnp.zeros(3)),
        inertia=el.SpatialInertia(1.0, jnp.asarray(inertia, dtype=float)),
    )], name="rig")
    ticks = int(round(t_end_s * SIM_HZ))
    with _override(V, CMQ=0.0):
        ex = w.build(el.six_dof(sys=air_torque, integrator=el.Integrator.Rk4), simulation_rate=SIM_HZ,
                     max_ticks=ticks)
        ex.run(ticks)
    h_ = ex.history(["rig.world_pos", "rig.world_vel"])
    wp = np.asarray(h_["rig.world_pos"].to_list(), dtype=float)
    wv = np.asarray(h_["rig.world_vel"].to_list(), dtype=float)
    return rotation_matrix(wp[:, :4]), wv[:, :3], np.arange(len(wp)) / SIM_HZ


def rig_stiffness(speed: float, h: float, alpha_deg: float = RIG_ALPHA0_DEG) -> float:
    """K = -q S D dCm/dalpha"""
    from . import vehicle as V
    mach = speed / float(sound_speed(float(h) - GEOID_N_M))
    kn = float(knudsen(h))
    q_dyn = 0.5 * float(air_density(h)) * speed**2
    a = np.radians(alpha_deg)
    slope = float(cm_about_cg(a, mach, kn)) / a
    return -q_dyn * V.REF_AREA_M2 * V.DIAMETER_M * slope


def peak_frequency(t: np.ndarray, signal: np.ndarray, positive: bool) -> float:
    """strongest frequency of a complex signal (FFT)"""
    n = len(t)
    dt = t[1] - t[0]
    m = 16 * n
    spec = np.abs(np.fft.fft((signal - signal.mean()) * np.hanning(n), m))
    freqs = np.fft.fftfreq(m, dt) * 2 * np.pi
    side = freqs > 0 if positive else freqs < 0
    k = np.flatnonzero(side)[np.argmax(spec[side])]
    y0, y1, y2 = np.log(spec[k - 1]), np.log(spec[k]), np.log(spec[k + 1])
    shift = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return float(freqs[k] + shift * (freqs[1] - freqs[0]))


def check_aero_moments(world_pos: np.ndarray, world_vel: np.ndarray, clock: np.ndarray,
                       k_peak: int, k_drogue: int) -> None:
    """check 19: aero moments"""
    from . import vehicle as V
    from . import world as W
    results = []
    lines = []

    # a.
    n = np.array([1.0, 0.0, 0.0])
    e = np.array([0.0, 1.0, 0.0])
    r = 0.1 * n
    m0 = np.array([0.3, -0.2, 0.5])
    d_axial = np.abs(np.asarray(transfer_moment(m0, r, -100.0 * n)) - m0).max()
    d_normal = np.asarray(transfer_moment(m0, r, 100.0 * e)) - m0
    want = 0.1 * 100.0 * np.cross(n, e)
    ok_a = d_axial < 1e-12 and np.abs(d_normal - want).max() < 1e-12
    results.append(ok_a)
    lines.append(f"  {tag(ok_a)} a. moment transfer {np.linalg.norm(d_normal):.3f} N m (expect 10)")

    # b.
    worst_f, worst_t = 0.0, 0.0
    for k in (0, k_peak, k_drogue - 1):
        pos, vel = world_pos[k, 4:7], world_vel[k, 3:6]
        v_air = np.asarray(air_velocity(pos, vel))
        h = float(geodetic(pos)[0])
        v_hat = v_air / np.linalg.norm(v_air)
        f, tq, al = capsule_aero(jnp.asarray(v_hat), jnp.zeros(3), jnp.asarray(v_air), h)
        speed = np.linalg.norm(v_air)
        old = -0.5 * float(air_density(h)) * speed * v_air * float(drag_coefficient(speed, h)) * REF_AREA_M2
        worst_f = max(worst_f, np.abs(np.asarray(f) - old).max() / np.linalg.norm(old))
        worst_t = max(worst_t, float(np.abs(np.asarray(tq)).max()))
    ok_b = worst_f < 1e-6 and worst_t < 1e-6
    results.append(ok_b)
    lines.append(f"  {tag(ok_b)} b. alpha 0 matches old drag to {worst_f:.0e}, torque {worst_t:.0e}")

    # c.
    a_deg = V.M7_ALPHA_DEG
    bridge_err = 0.0
    for kn, traced in ((0.136, V.CM36_KN0136), (0.03, V.CM36_KN003)):
        bridged = V.CM36_CONT + (V.CM36_FM - V.CM36_CONT) * float(V.bridge_weight(kn))
        bridge_err = max(bridge_err, float(np.abs(bridged - traced).max()))
    fm_from_fig2 = (np.interp(a_deg, V.FM_ALPHA_DEG, V.FM_CM_NOSE)
                    + V.CM_REF_X_D * np.interp(a_deg, V.FM_ALPHA_DEG, V.FM_CN))
    fig_err = float(np.abs(fm_from_fig2 - V.CM36_FM).max())
    cp = lambda cm, cn: -cm / cn
    i12 = int(np.argmin(np.abs(V.A5_MACH - 12.2)))
    i7 = int(np.argmin(np.abs(V.A5_MACH - 7.15)))
    i10 = int(np.argmin(np.abs(V.FM_ALPHA_DEG - 10)))
    cps = [(cp(V.A5_CM_NOSE[i12], V.A5_CN[i12]), 0.72, "Mach 12.2"),
           (cp(V.A5_CM_NOSE[i7], V.A5_CN[i7]), 0.58, "Mach 7.15"),
           (cp(V.FM_CM_NOSE[i10], V.FM_CN[i10]), 0.26, "free-molecular")]
    cp_err = max(abs(c - want) for c, want, _ in cps)
    # Kn where C_m at 5 deg crosses zero
    lo, hi = np.log10(V.KN_CONTINUUM), np.log10(V.KN_FREE_MOLECULAR)
    a5 = np.radians(5.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(cm_about_cg(a5, 40.0, 10**mid)) < 0:
            lo = mid
        else:
            hi = mid
    kn_neutral = 10 ** (0.5 * (lo + hi))
    ok_c = bridge_err < 0.003 and fig_err < 0.012 and cp_err < 0.02 and 0.09 / 1.5 < kn_neutral < 0.09 * 1.5
    results.append(ok_c)
    lines.append(f"  {tag(ok_c)} c. bridge {bridge_err:.4f}, fig 2 vs 7 {fig_err:.4f}, cp "
                 + "/".join(f"{c:.2f}" for c, _, _ in cps) + f" D (paper 0.72/0.58/0.26), neutral Kn {kn_neutral:.3f}")

    # d.
    I = np.asarray(INERTIA_KGM2, dtype=float)
    K = rig_stiffness(PITCH_RIG_V_MPS, PITCH_RIG_H_M)
    R, _, t = aero_rig(I, RIG_ALPHA0_DEG, 0.0, PITCH_RIG_V_MPS, PITCH_RIG_H_M, 6.0)
    theta = np.arctan2(R[:, 1, 0], R[:, 0, 0])  # signed tilt in the x-y plane
    up = np.flatnonzero((theta[:-1] < 0) & (theta[1:] >= 0))
    crossings = t[up] - theta[up] / (theta[up + 1] - theta[up]) * (t[1] - t[0])
    w_meas = 2 * np.pi / np.mean(np.diff(crossings))
    w_theory = np.sqrt(K / I[2])
    err_d = w_meas / w_theory - 1
    ok_d = abs(err_d) < 0.01
    results.append(ok_d)
    lines.append(f"  {tag(ok_d)} d. pitch {w_meas:.3f} rad/s vs sqrt(K/I) {w_theory:.3f}")

    # e.
    I_t = 0.5 * (I[1] + I[2])
    I_sym = np.array([I[0], I_t, I_t])
    speeds = np.linspace(300.0, 3000.0, 271)
    ratios = np.array([rig_stiffness(s, SPIN_RIG_H_M) / I_t for s in speeds])
    v_spin = float(speeds[np.argmin(np.abs(ratios - SPIN_RIG_TARGET))])
    K = rig_stiffness(v_spin, SPIN_RIG_H_M)
    p = SPIN_RAD_S
    root = np.sqrt((I[0] * p) ** 2 + 4 * I_t * K)
    w_plus, w_minus = (I[0] * p + root) / (2 * I_t), (I[0] * p - root) / (2 * I_t)
    R, _, t = aero_rig(I_sym, RIG_ALPHA0_DEG, p, v_spin, SPIN_RIG_H_M, 60.0)
    xi = R[:, 1, 0] + 1j * R[:, 2, 0]
    m_plus, m_minus = peak_frequency(t, xi, True), peak_frequency(t, xi, False)
    err_e = max(abs(m_plus / w_plus - 1), abs(m_minus / w_minus - 1))
    ok_e = err_e < 0.02
    results.append(ok_e)
    lines.append(f"  {tag(ok_e)} e. spinning wobbles {m_plus:+.3f} / {m_minus:+.3f} vs {w_plus:+.3f} / {w_minus:+.3f} rad/s")

    # f.
    rho = float(air_density(FM_RIG_H_M))
    k_per_q = abs(rig_stiffness(1.0, FM_RIG_H_M)) / (0.5 * rho)  # |K| / q (free-molecular: no Mach)
    k_unstable_sign = rig_stiffness(1.0, FM_RIG_H_M) < 0
    peaks = {}
    for s_g in (2.0, 0.5):
        k_abs = (I[0] * p) ** 2 / (4 * I_t * s_g)
        speed = np.sqrt(2 * (k_abs / k_per_q) / rho)
        R, _, t = aero_rig(I_sym, RIG_ALPHA0_DEG, p, speed, FM_RIG_H_M, 30.0)
        peaks[s_g] = float(np.degrees(np.max(angle_between(R[:, :, 0], np.array([1.0, 0.0, 0.0])))))
    ok_f = k_unstable_sign and peaks[2.0] < 5.0 and peaks[0.5] > 30.0
    results.append(ok_f)
    lines.append(f"  {tag(ok_f)} f. S_g 2 -> {peaks[2.0]:.1f} deg, S_g 0.5 -> {peaks[0.5]:.0f} deg")

    # g.
    def to_drogue(hz: float):
        saved = W.SIM_HZ
        W.SIM_HZ = hz
        try:
            df = W.run(float(clock[k_drogue]) + 2.0)
        finally:
            W.SIM_HZ = saved
        c = lambda name: np.asarray(df[f"capsule.{name}"].to_list(), dtype=float)
        wp, wv, ph = c("world_pos"), c("world_vel"), c("phase").ravel()
        kd = int(np.argmax(ph >= DROGUE))
        nose = rotation_matrix(wp[:, :4])[:, :, 0]
        va = np.asarray(air_velocity(wp[:, 4:7], wv[:, 3:6]))
        t = c("sim_time").ravel()
        return float(t[kd]), t, np.degrees(angle_between(nose, va))
    t1, tt1, a1 = to_drogue(SIM_HZ)
    t2, tt2, a2 = to_drogue(REFINED_HZ)
    # compare at the same times (every coarse row is also a fine row), up to 1 s before the drogue
    step = int(round(REFINED_HZ / SIM_HZ))
    n = int(np.searchsorted(tt1, min(t1, t2) - 1.0))
    same_t = np.abs(tt1[:n] - tt2[::step][:n]).max()
    da = np.abs(a1[:n] - a2[::step][:n])
    ok_g = abs(t1 - t2) <= 2.0 / SIM_HZ + 1e-9 and same_t < 1e-9 and da.max() < ALPHA_STEP_TOL_DEG
    results.append(ok_g)
    lines.append(f"  {tag(ok_g)} g. {SIM_HZ:.0f} vs {REFINED_HZ:.0f} Hz: drogue {t1:.2f} / {t2:.3f} s, alpha off by {da.max():.3f} deg")

    print(f"check 19 {tag(all(results))} aero moments")
    for line in lines:
        print(line)


# check 20
CONING_TEST_S = 30.0  # s: ~20 coning turns at 13.5 rpm
TRIM_RIGS = ((15.0, 50_000.0), (7.0, 40_000.0))
TRIM_TEST_S = 8.0  # s: many pitch swings in either rig
TRIM_TOL = 0.05


def check_attitude() -> None:
    """check 20: attitude disturbances"""
    from . import attitude as AT
    from . import vehicle as V
    from . import world as W
    results, lines = [], []
    p = V.SPIN_RAD_S
    I = np.asarray(V.INERTIA_KGM2, dtype=float)

    # a.
    I_t = 0.5 * (I[1] + I[2])
    I_sym = np.array([I[0], I_t, I_t])
    w_t = np.radians(V.TIPOFF_3SIGMA_DEG_S)
    R, w_w, _ = free_spin(I_sym, [p, w_t, 0.0], CONING_TEST_S)
    L = np.einsum("ij,j,kj,k->i", R[0], I_sym, R[0], w_w[0])
    cone = np.degrees(angle_between(R[:, :, 0], L[None, :]))
    cone_theory = np.degrees(np.arctan(I_t * w_t / (I[0] * p)))
    err_a = max(abs(cone.max() / cone_theory - 1), abs(cone.min() / cone_theory - 1))
    ok_a = err_a < 0.01
    results.append(ok_a)
    lines.append(f"  {tag(ok_a)} a. coning {cone.min():.3f}-{cone.max():.3f} deg vs theory {cone_theory:.3f}")

    # b.
    set_pt, set_tip, set_ph = 2.0, 6.0, 45.0
    with _override(V, POINTING_ERROR_DEG=set_pt, POINTING_PHASE_DEG=set_ph,
                   TIPOFF_RATE_DEG_S=set_tip, TIPOFF_PHASE_DEG=set_ph + 90.0):
        df = W.run(0.02)
    wp0 = np.asarray(df["capsule.world_pos"].to_list(), dtype=float)[0]
    wv0 = np.asarray(df["capsule.world_vel"].to_list(), dtype=float)[0]
    nose = rotation_matrix(wp0[:4])[:, 0]
    u = np.asarray(air_velocity(wp0[4:7], wv0[3:6]))
    u = u / np.linalg.norm(u)
    e1, e2 = W.side_axes(u, wp0[4:7])
    off = float(np.degrees(angle_between(nose, u)))
    side = nose - (nose @ u) * u
    ph_nose = float(np.degrees(np.arctan2(side @ e2, side @ e1)))
    w0 = wv0[:3]
    spin = float(w0 @ nose)
    w_side = w0 - spin * nose
    f1, f2 = W.side_axes(nose, wp0[4:7])
    ph_rate = float(np.degrees(np.arctan2(w_side @ f2, w_side @ f1)))
    rate = float(np.degrees(np.linalg.norm(w_side)))
    err_b = max(abs(off - set_pt), abs(ph_nose - set_ph), abs(ph_rate - (set_ph + 90.0)), abs(rate - set_tip))
    ok_b = err_b < 1e-6 and abs(spin / p - 1) < 1e-9
    results.append(ok_b)
    lines.append(f"  {tag(ok_b)} b. entry state off by {err_b:.1e}")

    # c.
    delta = float(np.hypot(V.CG_OFFSET_M[1], V.CG_OFFSET_M[2]))
    trims = []
    for mach, h in TRIM_RIGS:
        speed = mach * float(sound_speed(h - GEOID_N_M))
        kn = float(knudsen(h))
        ca0 = float(drag_coefficient(speed, h))

        def imbalance(a_rad):
            return -float(cm_about_cg(a_rad, mach, kn)) - delta / V.DIAMETER_M * ca0 * float(V.axial_ratio(a_rad, kn))
        lo, hi = np.radians(0.01), np.radians(30.0)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if imbalance(mid) < 0 else (lo, mid)
        exact = np.degrees(0.5 * (lo + hi))
        R, _, _ = aero_rig(I, 0.0, 0.0, speed, h, TRIM_TEST_S, cg_offset=V.CG_OFFSET_M)
        swing = np.degrees(angle_between(R[:, :, 0], np.array([1.0, 0.0, 0.0])))
        middle = 0.5 * (swing.min() + swing.max())
        trims.append((mach, middle, exact))
    err_c = max(abs(m / e - 1) for _, m, e in trims)
    ok_c = err_c < TRIM_TOL
    results.append(ok_c)
    lines.append(f"  {tag(ok_c)} c. trim " + ", ".join(f"mach {m:g} {mid:.2f} vs {ex:.2f} deg" for m, mid, ex in trims))

    # d.
    off_diag = np.asarray(V.INERTIA_OFF_DIAG_KGM2, dtype=float)

    def tensor(od):
        return np.array([[I[0], od[0], od[1]], [od[0], I[1], od[2]], [od[1], od[2], I[2]]])
    R, w_w, _ = free_spin(I, [p, 0.0, 0.0], SPIN_TEST_S, off_diag=off_diag)
    drift = {}
    for label, od in (("ours", off_diag), ("other sign", -off_diag)):
        Lw = np.einsum("nij,jk,nlk,nl->ni", R, tensor(od), R, w_w)
        drift[label] = float(np.max(np.linalg.norm(Lw - Lw[0], axis=1)) / np.linalg.norm(Lw[0]))
    ok_d = drift["ours"] < 1e-6 and drift["other sign"] > 1e-4
    results.append(ok_d)
    lines.append(f"  {tag(ok_d)} d. L drift {drift['ours']:.1e}, other sign {drift['other sign']:.1e}")

    # e.
    disturbed = {**AT.POINTING, **AT.TIPOFF}
    claims = {}
    for rpm in (5.0, 13.5, 16.0):
        _, claims[rpm] = AT.fly({**disturbed, "SPIN_RAD_S": rpm * 2 * np.pi / 60})
    ok_f = (claims[5.0]["alpha_thin_max"] > 30.0 and claims[13.5]["alpha_heating"] < 10.0
            and claims[16.0]["alpha_heating"] < 10.0)
    results.append(ok_f)
    lines.append(f"  {tag(ok_f)} e. 5 rpm thin air {claims[5.0]['alpha_thin_max']:.0f} deg, heating "
                 f"{claims[13.5]['alpha_heating']:.1f} / {claims[16.0]['alpha_heating']:.1f} deg at 13.5 / 16 rpm")

    print(f"check 20 {tag(all(results))} attitude")
    for line in lines:
        print(line)


# check 21
BRANCH_TEST_S = 520.0  # past the main timer
BARO_WINS_TIMER_S = 400.0  # nominal is a near tie, so stretch the timer when baro has to win
HALF_TICK_S = 0.5 / SIM_HZ


def check_sequencer_branches() -> None:
    """check 21: baro first, timer first, both at once"""
    from . import world as W
    from . import vehicle as V

    def fly(world=None, vehicle=None) -> dict:
        with _override(W, **(world or {})), _override(V, **(vehicle or {})):
            df = run(BRANCH_TEST_S)
        phase = np.asarray(df["capsule.phase"].to_list(), dtype=float).ravel()
        deploy = np.asarray(df["capsule.deploy_time"].to_list(), dtype=float).ravel()
        cause = np.asarray(df["capsule.main_cause"].to_list(), dtype=float).ravel()
        k_d, k_m = int(np.argmax(phase >= DROGUE)), int(np.argmax(phase >= MAIN))
        return {"t_drogue": deploy[k_d], "t_main": deploy[k_m], "cause": cause[-1],
                "requests": len(np.unique(deploy[deploy >= 0]))}  # deploy_time changes once per chute

    results, lines = [], []

    # a. long timer: baro wins
    a = fly(vehicle={"MAIN_TIMER_S": BARO_WINS_TIMER_S})
    gap = a["t_main"] - a["t_drogue"]
    ok_a = a["cause"] == CAUSE_BARO and gap < BARO_WINS_TIMER_S and a["requests"] == 2
    results.append(ok_a)
    lines.append(f"  {tag(ok_a)} a. baro first, main {gap:.2f} s after drogue (timer {BARO_WINS_TIMER_S})")

    # b. pressure invalid: timer wins on time
    b = fly(world={"PRESSURE_VALID": False})
    gap = b["t_main"] - b["t_drogue"]
    ok_b = b["cause"] == CAUSE_TIMER and abs(gap - MAIN_TIMER_S) < 3 * HALF_TICK_S and b["requests"] == 2  # > fires a tick late
    results.append(ok_b)
    lines.append(f"  {tag(ok_b)} b. pressure invalid, timer fires {gap:.2f} s after drogue")

    # c. timer set to run out on the baro's tick: both reasons, one request
    c = fly(vehicle={"MAIN_TIMER_S": a["t_main"] - a["t_drogue"] - HALF_TICK_S})
    ok_c = c["cause"] == CAUSE_BOTH and c["t_main"] == a["t_main"] and c["requests"] == 2
    results.append(ok_c)
    lines.append(f"  {tag(ok_c)} c. same tick: cause {c['cause']:.0f} (both = {CAUSE_BOTH:.0f}), "
                 f"{c['requests']} requests")

    print(f"check 21 {tag(all(results))} sequencer branches")
    for line in lines:
        print(line)


def check_forecast_tags() -> None:
    """check 22: each decision only sees forecasts that existed"""
    from . import forecast as F
    H = F.H

    def name(t):
        f = F.current(t)
        return None if f is None else f.name

    cases = [  # (label, time, expected)
        ("release (E-4 h)", F.RELEASE_S, "pre_entry"),
        ("E-3 h", -3 * H, "pre_entry"),
        ("E-2 h", -2 * H, "revised"),
        ("entry", F.SEARCH_S, "revised"),
        ("E-10 h", -10 * H, None),
    ]
    results = [name(t) == want for _, t, want in cases]
    lo, hi = F.age_h(F.BY_NAME["revised"], F.SEARCH_S)
    results.append(abs(lo - 2.0) < 1e-9 and abs(hi - 4.0) < 1e-9)
    results.append(F.age_h(F.BY_NAME["pre_entry"], F.SEARCH_S) is None)  # a model has no age

    print(f"check 22 {tag(all(results))} forecast tags")
    for (label, t, want), ok in zip(cases, results):
        print(f"  {tag(ok)} {label}: {name(t)}")
    print(f"  {tag(results[-2])} balloon data at entry {lo:.1f}-{hi:.1f} h old")


# check 23
SENSOR_TEST_S = 150.0  # past the drogue
SWITCH_TEST_S = 520.0  # past the main


def check_sensors() -> None:
    """check 23: switches, logger and their faults"""
    from . import sensors as SE
    from . import vehicle as V
    from . import world as W
    tick = 1 / SIM_HZ

    def fly(t_end, world=None, vehicle=None) -> dict:
        with _override(W, **(world or {})), _override(V, **(vehicle or {})):
            df = run(t_end)
        out = {k: np.asarray(df[f"capsule.{k}"].to_list(), dtype=float).ravel()
               for k in ("sim_time", "phase", "decel_g", "decel_axial", "gsw_closed", "t_fall", "deploy_time",
                         "log_accel_hi", "log_accel_lo", "log_pressure", "log_temp")}
        t, ph = out["sim_time"], out["phase"]
        out["t_fall"] = out["t_fall"][-1]
        out["t_drogue"] = t[np.argmax(ph >= DROGUE)] if (ph >= DROGUE).any() else None
        out["t_main"] = t[np.argmax(ph >= MAIN)] if (ph >= MAIN).any() else None
        after_peak = t > t[np.argmax(out["decel_g"])]
        out["first_open"] = t[np.argmax(after_peak & (out["gsw_closed"] < 0.5))]
        return out

    results, lines = [], []

    def add(ok, text):
        results.append(ok)
        lines.append(f"  {tag(ok)} {text}")

    base = fly(SWITCH_TEST_S)
    t = base["sim_time"]

    # a. free fall: logger reads its bias
    first = (t > 0) & (t <= 1.0)
    off = base["log_accel_hi"][first] - V.ACCEL_BIAS_G
    add(np.abs(off).max() < 5 * V.ACCEL_SIGMA_G, f"a. free fall reads {base['log_accel_hi'][first].mean():.3f} g "
        f"(bias {V.ACCEL_BIAS_G})")

    # b. rates: new samples in one second (mid descent, where pressure isn't ~0)
    second = (t >= 300.0) & (t <= 301.0)

    def per_s(x):
        return int(np.count_nonzero(np.diff(x[second])))
    rates = (per_s(base["log_accel_hi"]), per_s(base["log_pressure"]), per_s(base["log_temp"]))
    add(rates == (V.ACCEL_HZ, V.PRES_HZ, V.TEMP_HZ), "b. samples per second %d / %d / %d" % rates)

    # c. axial vs total: same tick on a blunt body (the force is almost all axial)
    k = int(np.argmax(t >= base["first_open"]))
    mag = t[np.argmax((t > t[np.argmax(base["decel_g"])]) & (base["decel_g"] < G_TRIP_G))]
    ratio = base["decel_g"][k] / base["decel_axial"][k]
    add(abs(base["first_open"] - mag) <= tick + 1e-9 and abs(base["t_fall"] - base["first_open"] - 2 * tick) < 1e-6,
        f"c. axial edge {base['first_open']:.3f} s, total {mag:.3f} s (ratio {ratio:.5f}), debounced {base['t_fall']:.3f}")

    # d. rotational terms by hand
    z, x, y = np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    spin = float(SE.axial_decel(z, z, x, 1.414 * x, z, x))  # spin about the nose, sensor on the axis
    pitch = float(SE.axial_decel(z, z, x, np.array([0, 0, 1.0]), z, x))  # 1 rad/s pitch, 1 m forward
    wobble = float(SE.axial_decel(z, z, x, z, np.array([0, 0, 1.0]), y))  # 1 rad/s^2, 1 m to the side
    add(abs(spin) < 1e-12 and abs(pitch - 1.0) < 1e-12 and abs(wobble - 1.0) < 1e-12,
        f"d. spin on axis {spin:.1f}, pitch w^2 r {pitch:.1f}, wobble alpha r {wobble:.1f} m/s^2")

    # e. negative control: lo saturates through the peak, so its peak can't be graded
    lo_at_clip = (base["log_accel_lo"] >= V.ACCEL_LO_G).sum() * tick
    hi_peak = base["log_accel_hi"].max()
    add(lo_at_clip > 20 and abs(hi_peak - base["decel_g"].max()) < 0.1,
        f"e. lo clipped at {V.ACCEL_LO_G:.0f} g for {lo_at_clip:.1f} s (peak not gradable), hi peak {hi_peak:.2f}")

    # f. 3 g edge from the logger vs the switch: sensor error, graded on its own
    trend = (t > base["first_open"] - 5.0) & (t < base["first_open"] + 1.0)  # long enough to average the wobble
    slope = np.polyfit(t[trend], base["decel_axial"][trend], 1)[0]
    after = t > t[np.argmax(base["log_accel_hi"])]
    logged = t[np.argmax(after & (base["log_accel_hi"] < G_TRIP_G))]
    limit = (V.ACCEL_BIAS_G + 4 * V.ACCEL_SIGMA_G) / abs(slope)
    add(abs(logged - base["first_open"]) < limit, f"f. logger edge {logged - base['first_open']:+.3f} s from the "
        f"switch (bias + noise allow {limit:.2f})")

    # g. bad reads across the edge: edge on the first good read after, no false one
    t0, t1 = base["first_open"] - 0.02, base["first_open"] + 0.03
    g = fly(SENSOR_TEST_S, world={"GSW_INVALID": ((t0, t1),)})
    first_good = t[np.argmax(t >= t1)]
    add(abs(g["t_fall"] - (first_good + 2 * tick)) < 0.5 * tick,
        f"g. bad reads {t0:.3f}-{t1:.3f} s: edge {g['t_fall']:.3f} (first good read {first_good:.3f} + 2)")

    # h. vibration: decel falls slowly (and ripples with the wobble), so flicker moves the edge by
    # about flicker / slope; debounce should do no worse than none
    vib = 0.1
    h3 = fly(SENSOR_TEST_S, world={"VIBRATION_G": vib})
    h1 = fly(SENSOR_TEST_S, world={"VIBRATION_G": vib}, vehicle={"DEBOUNCE_N": 1})
    d3, d1 = h3["t_fall"] - base["t_fall"], h1["t_fall"] - base["t_fall"]
    band = 3 * vib / abs(slope)
    add(abs(d3) < band and d3 >= d1, f"h. {vib} g flicker: edge {d3:+.2f} s (no debounce {d1:+.2f}, "
        f"3 sigma / slope {band:.1f})")

    # i. port lag: the baroswitch trips tau later
    i1 = fly(SWITCH_TEST_S, vehicle={"MAIN_TIMER_S": BARO_WINS_TIMER_S})
    i0 = fly(SWITCH_TEST_S, vehicle={"MAIN_TIMER_S": BARO_WINS_TIMER_S, "BARO_TAU_S": 0.0})
    lag = i1["t_main"] - i0["t_main"]
    add(abs(lag - V.BARO_TAU_S) <= tick + 1e-9, f"i. port lag {V.BARO_TAU_S} s: main {lag:+.3f} s later")

    # j. stuck g-switch: no drogue, so no main either (single point of failure here)
    jo = fly(SENSOR_TEST_S, world={"GSW_STUCK": "open"})
    jc = fly(SENSOR_TEST_S, world={"GSW_STUCK": "closed"})
    add(jo["phase"].max() == ENTRY and jc["phase"].max() == ARMED,
        "j. stuck open never arms, stuck closed never sees the edge: no chutes either way")

    # k. reset: harmless while the switch is closed, fatal after the edge
    k1 = fly(SENSOR_TEST_S, world={"RESET_S": 100.0})
    k2 = fly(SENSOR_TEST_S, world={"RESET_S": 125.0})
    add(k1["t_drogue"] == base["t_drogue"] and k2["t_drogue"] is None,
        f"k. reset at 100 s: drogue {k1['t_drogue']:.2f} s as usual; at 125 s: no drogue")

    print(f"check 23 {tag(all(results))} switches and logger")
    for line in lines:
        print(line)


# check 24
def check_ablation(done: np.ndarray, mass: np.ndarray, clock: np.ndarray, phase: np.ndarray,
                   alt: np.ndarray, speed: np.ndarray) -> None:
    """check 24: heat shield mass loss and the cg it moves"""
    from . import vehicle as V
    from .world import cg_from_nose, stagnation_heating
    results, lines = [], []

    def add(ok, line):
        results.append(bool(ok))
        lines.append(f"  {tag(ok)} {line}")

    # a. the total: a constant recession over the forebody area worked out by hand
    d = 5e-3
    cap = 2 * np.pi * V.NOSE_RADIUS_M**2 * (1 - np.cos(np.radians(30.0)))
    r_t = V.NOSE_RADIUS_M * np.sin(np.radians(30.0))
    cone = np.pi * (r_t + V.DIAMETER_M / 2) * (V.DIAMETER_M / 2 - r_t) / np.sin(np.radians(60.0))
    with _override(V, RECESSION_APEX_M=d, RECESSION_EDGE_M=d):
        flat, _ = V._ablation()
    hand = V.PICA_DENSITY_KG_M3 * d * (cap + cone)
    add(abs(flat / hand - 1) < 1e-3, f"a. {d * 1e3:.0f} mm flat: {flat:.4f} kg vs hand {hand:.4f} kg "
        f"(area {cap + cone:.3f} m^2); CT profile {V.ABLATION_MASS_KG:.3f} kg at {V.ABLATION_X_FROM_NOSE_M:.3f} m")

    # b. burned share: rises, ends near 1, nothing after the drogue
    k_d = int(np.argmax(phase >= DROGUE))
    end = float(done[-1])
    add(np.all(np.diff(done) >= 0) and abs(end - 1) < 0.02 and end - done[k_d] < 1e-3,
        f"b. burned share ends at {end:.4f}, {end - done[k_d]:.1e} of it after the drogue")

    # c. half of it goes near peak heating
    q = np.asarray(stagnation_heating(alt[:k_d], speed[:k_d]))
    t_peak, t_half = clock[int(np.argmax(q))], clock[int(np.argmax(done >= 0.5 * end))]
    add(abs(t_half - t_peak) < 5.0, f"c. half burned at {t_half:.1f} s, peak heating {t_peak:.1f} s")

    # d. the body's mass is what was burned
    book = V.MASS_KG - done * V.ABLATION_MASS_KG
    add(np.max(np.abs(mass - book)) < 1e-9, f"d. mass {mass[0]:.3f} -> {mass[-1]:.3f} kg, "
        f"off the books by {np.max(np.abs(mass - book)):.1e}")

    # e. cg of what's left, from moments
    lost = end * V.ABLATION_MASS_KG
    x_moments = (V.MASS_KG * V.CG_FROM_NOSE_M - lost * V.ABLATION_X_FROM_NOSE_M) / (V.MASS_KG - lost)
    x_sim = float(cg_from_nose(end))
    add(abs(x_sim - x_moments) < 1e-12, f"e. cg {(x_sim - V.CG_FROM_NOSE_M) * 1e3:.2f} mm aft "
        f"(moments {(x_moments - V.CG_FROM_NOSE_M) * 1e3:.2f})")

    print(f"check 24 {tag(all(results))} ablation")
    for line in lines:
        print(line)


# radar track on the chutes, digitized from BET Fig. 9 (data/digitize_fig9.py)
_FIG9_PATH = pathlib.Path(__file__).parent.parent / "data" / "bet_fig9_track.csv"
RADAR_STEP_S = 5.0  # ASSUMPTION: not printed, the markers' gaps on our clock bunch at multiples of 5 s
RADAR_STEP_TOL = 0.02
RADAR_ALT_RMS_M = 300.0  # ~4 px of marker height in the figure


def check_radar_track() -> None:
    """check 25: forced flight vs the radar track, marker by marker"""
    from . import scenario as S
    from . import world as W, vehicle as V, atmosphere as A
    from .run import CASES

    world, atmosphere, _ = CASES["reconstruct"]
    with (S.override(W, **{**S.BASE_WORLD, **world}), S.override(V, **S.BASE_VEHICLE),
          S.override(A, **{**S.BASE_ATMOSPHERE, **atmosphere})):
        df = run(S.T_END_S)
        pos = np.asarray(df["capsule.world_pos"].to_list(), dtype=float)[:, 4:7]
        clock = np.asarray(df["capsule.sim_time"].to_list(), dtype=float)
        h = np.asarray(geodetic(pos)[0]) - GEOID_N_M
        lat, lon = (np.asarray(x) for x in lat_lon(pos, clock))

    kind = np.loadtxt(_FIG9_PATH, delimiter=",", skiprows=1, usecols=0, dtype=str)
    r_lat, r_lon, r_alt = np.loadtxt(_FIG9_PATH, delimiter=",", skiprows=1, usecols=(2, 3, 4), unpack=True)
    r_alt = r_alt * 1e3
    m = kind == "marker"
    down = clock > 60.0  # past the peak, height only falls
    when = np.interp(-r_alt[m], -h[down], clock[down])  # our time at each marker's height

    # a. radar steps: count them in each gap, then our seconds per step
    steps = np.r_[0, np.cumsum(np.maximum(np.round(np.diff(when) / RADAR_STEP_S), 1))]
    per_step, t0 = np.polyfit(steps, when, 1)
    scatter = np.std(when - (per_step * steps + t0))
    ok_a = abs(per_step / RADAR_STEP_S - 1) < RADAR_STEP_TOL
    # b. our height at the radar's times, start time fitted
    t_radar = np.mean(when - RADAR_STEP_S * steps) + RADAR_STEP_S * steps
    dh = np.interp(t_radar, clock, h) - r_alt[m]
    rms = float(np.sqrt(np.mean(dh**2)))
    ok_b = rms < RADAR_ALT_RMS_M
    print(f"check 25 {tag(ok_a and ok_b)} radar track, {m.sum()} markers {r_alt[m][0] / 1e3:.1f} -> "
          f"{r_alt[m][-1] / 1e3:.1f} km")
    print(f"  {tag(ok_a)} a. {per_step:.3f} s of ours per radar step (assumed {RADAR_STEP_S}), "
          f"scatter {scatter:.2f} s, {int(steps[-1]) - m.sum() + 1} steps missing")
    print(f"  {tag(ok_b)} b. height at the radar times off {rms:.0f} m rms, worst {np.abs(dh).max():.0f} m, "
          f"first point {t_radar[0]:.1f} s (limit {RADAR_ALT_RMS_M:.0f} m rms)")

    # c. drift between radar points, not graded: it's the forecast winds against the real ones
    print("  c. drift, radar vs ours (km east, north), not graded:")
    for a, b in [(0, int(np.flatnonzero(m)[-1])), (int(np.flatnonzero(m)[-1]), len(r_alt) - 1)]:
        ours = [(np.interp(-r_alt[k], -h[down], lat[down]), np.interp(-r_alt[k], -h[down], lon[down])) for k in (a, b)]
        re, rn = east_north_km(r_lat[b], r_lon[b], r_lat[a], r_lon[a])
        oe, on = east_north_km(ours[1][0], ours[1][1], ours[0][0], ours[0][1])
        print(f"     {r_alt[a] / 1e3:5.2f} -> {r_alt[b] / 1e3:5.2f} km: radar {re:5.2f} {rn:5.2f}, "
              f"ours {oe:5.2f} {on:5.2f}")


def _override(module, **values):
    """late import (scenario imports check)"""
    from .scenario import override
    return override(module, **values)


if __name__ == "__main__":
    check()
