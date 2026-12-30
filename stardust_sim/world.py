"""the Elodin world for the Stardust capsule

Run the self-check:  uv run python -m stardust_sim.check
"""
import pathlib
import typing as ty
import elodin as el
import jax
import jax.numpy as jnp
import numpy as np
from dataclasses import field

from . import vehicle as V  # the capsule's numbers and their sources
from . import atmosphere as A # atmospheric constants and calculations
from . import sensors as SE  # switch and logger math

# ---- Earth
MU_EARTH = 3.986004418e14  # m^3/s^2: G times Earth's mass (WGS 84)
# J2 (WGS 84 / EGM96)
J2_EARTH = 1.08262983e-3
R_EARTH = 6_371_000.0
# WGS 84
WGS84_A_M = 6_378_137.0  # m: equatorial radius
WGS84_F = 1 / 298.257223563  # flattening
WGS84_B_M = WGS84_A_M * (1 - WGS84_F)  # m: polar radius, ~6,356,752 m
WGS84_E2 = WGS84_F * (2 - WGS84_F)  # first eccentricity squared
WGS84_EP2 = WGS84_E2 / (1 - WGS84_E2)  # second eccentricity squared
RHO0 = 1.225  # kg/m^3: air density at sea level

P0_PA = 101_325.0  # Pa: air pressure at sea level
G0 = 9.80665  # m/s^2: one "g"
MEAN_FREE_PATH_SL_M = 6.63e-8

# ground spring-damper
GROUND_HZ = 5.0
GROUND_ZETA = 1.0
GROUND_FRICTION = 3.0  # 1/s: how fast sideways sliding is stopped
GROUND_SPIN_DAMPING = 3.0  # 1/s: same for turning, so the spin stops once it's down
OMEGA_EARTH = np.array([0.0, 0.0, 7.2921159e-5])

# True: entry-day MSIS density; pressure and sound speed stay 1976
USE_DAY_ATMOSPHERE = True
USE_WINDS = True
WIND_SCALE = 1.0 # adjusted for any "weakened storm" replay

# heights: ellipsoid (geodetic), MSL, above ground
GEOID_N_M = -18.70  # NOAA GEOID18
GROUND_MSL_M = 1291.3  # USGS 3DEP
GROUND_ELLIPSOID_M = GROUND_MSL_M + GEOID_N_M

# sequencer tests
PRESSURE_VALID = True  # False: baroswitch ignored, timer only
FORCED_DROGUE_S = None  # set both to fire the chutes at these times (reconstruction)
FORCED_MAIN_S = None
GSW_STUCK = None  # "open" or "closed"
GSW_INVALID = ()  # (start, end) s windows of bad g-switch reads
VIBRATION_G = 0.0  # rms flicker on the g-switch
RESET_S = None  # wipe the sequencer's memory here (only before the drogue)
SENSOR_SEED = 0



# ---- sequencer phases
ENTRY, ARMED, TIMING, DROGUE, MAIN, LANDED = 0.0, 1.0, 2.0, 3.0, 4.0, 5.0


CAUSE_NONE, CAUSE_TIMER, CAUSE_BARO, CAUSE_BOTH, CAUSE_FORCED = 0.0, 1.0, 2.0, 3.0, 4.0


# ---- entry state, CIRS 2006-01-15
_ENTRY_PATH = pathlib.Path(__file__).parent.parent / "data" / "entry_state_cirs.csv"
_entry = np.loadtxt(_ENTRY_PATH, delimiter=",", skiprows=1)
ENTRY_POS_M = _entry[0:3]
ENTRY_VEL_MPS = _entry[3:6]
ERA0_RAD = float(_entry[6]) # Earth Rotation Angle at t = 0 (rad)
ENTRY_UTC = "2006-01-15T09:56:42.30895" # exact moment the state is for

ENTRY_SPEED_MPS = np.linalg.norm(ENTRY_VEL_MPS)  # m/s, inertial
ENTRY_FPA_DEG = np.degrees(np.arcsin(np.dot(ENTRY_POS_M, ENTRY_VEL_MPS) / (np.linalg.norm(ENTRY_POS_M) * np.linalg.norm(ENTRY_VEL_MPS))))

# FPA offset (deg), + = shallower
ENTRY_FPA_OFFSET_DEG = 0.0

# radar track on the chutes (BET Fig. 9), for the editor's real-flight line
_radar = np.loadtxt(pathlib.Path(__file__).parent.parent / "data" / "bet_fig9_track.csv",
                    delimiter=",", skiprows=1, usecols=(2, 3, 4))
_radar = _radar[_radar[:, 2] < np.minimum.accumulate(np.r_[np.inf, _radar[:-1, 2]])]  # keep it falling
_lat, _lon = np.radians(_radar[:, 0]), np.radians(_radar[:, 1])
RADAR_MSL_M = _radar[:, 2] * 1e3
_h = RADAR_MSL_M + GEOID_N_M
_n = WGS84_A_M / np.sqrt(1 - WGS84_E2 * np.sin(_lat) ** 2)
RADAR_ECEF_M = np.stack([(_n + _h) * np.cos(_lat) * np.cos(_lon), (_n + _h) * np.cos(_lat) * np.sin(_lon),
                         (_n * (1 - WGS84_E2) + _h) * np.sin(_lat)], axis=1)

SIM_HZ = 200.0
DENSITY_FACTOR = None

def _c(name: str, shape: tuple = (), names: str | None = None, **extra):
    meta = {"element_names": names} if names else {}
    meta.update(extra)
    t = el.ComponentType(el.PrimitiveType.F64, shape)
    return ty.Annotated[jax.Array, el.Component(name, t, metadata=meta)]

SimTime = _c("sim_time")
DecelG = _c("decel_g")
Pressure = _c("pressure")
Phase = _c("phase")
TArmed = _c("t_armed")  
TFall = _c("t_fall")  
DeployTime = _c("deploy_time")  
MainCause = _c("main_cause")
# switches and the sequencer's timeline
DecelAxial = _c("decel_axial")  # g along the nose, what the g-switch feels
GswClosed = _c("gsw_closed")
GswValid = _c("gsw_valid")
BaroClosed = _c("baro_closed")
PPort = _c("p_port")  # pressure inside the baroswitch port
OpenCount = _c("open_count")  # g-switch reads open in a row
Requests = _c("requests")  # deploy commands sent
ChuteOpen = _c("chute_open")  # current canopy fully open
DrogueLeft = _c("drogue_s_left")  # -1 when not running
MainLeft = _c("main_s_left")
LocatorOn = _c("locator_on")  # recovery beacon, latched on at the main
CdA = _c("cda_m2")  # chute drag area right now, fill ramp included
WeatherVersion = _c("weather_version")  # which forecast this run flies, see weather_version()
LogSeq = _c("log_seq")  # logger readings taken; a gap means a dropped sample
Ablated = _c("ablated")  # share of the CT mass loss burned off so far, ~1 after the heating
# logger: synthetic, flagged
AccelHi = _c("log_accel_hi", simulated="true")
AccelLo = _c("log_accel_lo", simulated="true")
LogPressure = _c("log_pressure", simulated="true")
LogTemp = _c("log_temp", simulated="true")
# editor only: earth-fixed copies for the terrain scene, nothing reads them back
EcefPos = ty.Annotated[el.SpatialTransform, el.Component("ecef_pos", el.ComponentType.SpatialPosF64,
                                                         metadata={"element_names": "q0,q1,q2,q3,x,y,z"})]
AirVelEcef = _c("air_vel_ecef", (3,), "x,y,z")
BodyDragEcef = _c("body_drag_ecef", (3,), "x,y,z")  # the capsule's own aero force, N
DrogueDragEcef = _c("drogue_drag_ecef", (3,), "x,y,z")  # 0 unless the drogue is out
MainDragEcef = _c("main_drag_ecef", (3,), "x,y,z")
RadarTrackEcef = ty.Annotated[el.SpatialTransform, el.Component("radar_track_ecef", el.ComponentType.SpatialPosF64,
                                                                metadata={"element_names": "q0,q1,q2,q3,x,y,z"})]
AlphaDeg = _c("alpha_deg")  # total angle of attack, 0 after the drogue (3dof, attitude not flown)
SpinDps = _c("spin_dps")  # rate about the nose
HeatingWcm2 = _c("heating_w_cm2")  # sutton-graves at the nose


@el.dataclass
class Sequencer(el.Archetype):
    sim_time: SimTime = field(default_factory=lambda: jnp.float64(0.0))
    decel_g: DecelG = field(default_factory=lambda: jnp.float64(0.0))
    pressure: Pressure = field(default_factory=lambda: jnp.float64(0.0))
    phase: Phase = field(default_factory=lambda: jnp.float64(0))
    t_armed: TArmed = field(default_factory = lambda: jnp.float64(-1))
    t_fall: TFall = field(default_factory=lambda: jnp.float64(-1))
    deploy_time: DeployTime = field(default_factory = lambda: jnp.float64(-1))
    main_cause: MainCause = field(default_factory=lambda: jnp.float64(CAUSE_NONE))
    open_count: OpenCount = field(default_factory=lambda: jnp.float64(0))
    requests: Requests = field(default_factory=lambda: jnp.float64(0))
    chute_open: ChuteOpen = field(default_factory=lambda: jnp.float64(0))
    drogue_s_left: DrogueLeft = field(default_factory=lambda: jnp.float64(-1))
    main_s_left: MainLeft = field(default_factory=lambda: jnp.float64(-1))
    locator_on: LocatorOn = field(default_factory=lambda: jnp.float64(0))
    cda_m2: CdA = field(default_factory=lambda: jnp.float64(0))
    weather_version: WeatherVersion = field(default_factory=lambda: jnp.float64(weather_version()))


@el.dataclass
class Sensors(el.Archetype):
    decel_axial: DecelAxial = field(default_factory=lambda: jnp.float64(0.0))
    gsw_closed: GswClosed = field(default_factory=lambda: jnp.float64(0.0))
    gsw_valid: GswValid = field(default_factory=lambda: jnp.float64(1.0))
    baro_closed: BaroClosed = field(default_factory=lambda: jnp.float64(0.0))
    p_port: PPort = field(default_factory=lambda: jnp.float64(0.0))
    log_accel_hi: AccelHi = field(default_factory=lambda: jnp.float64(0.0))
    log_accel_lo: AccelLo = field(default_factory=lambda: jnp.float64(0.0))
    log_pressure: LogPressure = field(default_factory=lambda: jnp.float64(0.0))
    log_temp: LogTemp = field(default_factory=lambda: jnp.float64(0.0))
    log_seq: LogSeq = field(default_factory=lambda: jnp.float64(0.0))


@el.dataclass
class Ablation(el.Archetype):
    ablated: Ablated = field(default_factory=lambda: jnp.float64(0.0))


@el.dataclass
class Display(el.Archetype):
    ecef_pos: EcefPos = field(default_factory=lambda: el.SpatialTransform())
    air_vel_ecef: AirVelEcef = field(default_factory=lambda: jnp.zeros(3))
    body_drag_ecef: BodyDragEcef = field(default_factory=lambda: jnp.zeros(3))
    drogue_drag_ecef: DrogueDragEcef = field(default_factory=lambda: jnp.zeros(3))
    main_drag_ecef: MainDragEcef = field(default_factory=lambda: jnp.zeros(3))
    radar_track_ecef: RadarTrackEcef = field(default_factory=lambda: el.SpatialTransform())
    alpha_deg: AlphaDeg = field(default_factory=lambda: jnp.float64(0.0))
    spin_dps: SpinDps = field(default_factory=lambda: jnp.float64(0.0))
    heating_w_cm2: HeatingWcm2 = field(default_factory=lambda: jnp.float64(0.0))


def weather_version() -> float:
    """0 no wind, 1 GRAM model (pre-entry), 2 balloon (revised), 3 weakened balloon, 4 SLC after landing"""
    if not USE_WINDS:
        return 0.0
    if A.WIND_TABLE in ("gram_nominal", "mc"):
        return 1.0
    if A.WIND_TABLE == "slc_12z":
        return 4.0
    return 2.0 if WIND_SCALE == 1.0 else 3.0


def entry_state() -> tuple[np.ndarray, np.ndarray]:
    """entry position and velocity, with the FPA offset"""
    pos, vel = ENTRY_POS_M.copy(), ENTRY_VEL_MPS.copy()
    if ENTRY_FPA_OFFSET_DEG == 0.0:
        return pos, vel
    r_hat = pos / np.linalg.norm(pos)
    v_up = vel @ r_hat
    horizontal = vel - v_up * r_hat
    t_hat = horizontal / np.linalg.norm(horizontal)
    gamma = np.arctan2(v_up, np.linalg.norm(horizontal)) + np.radians(ENTRY_FPA_OFFSET_DEG)
    return pos, np.linalg.norm(vel) * (np.cos(gamma) * t_hat + np.sin(gamma) * r_hat)


# ---- Systems
def ground_velocity(r, v):
    """velocity relative to the rotating ground"""
    return v - jnp.cross(OMEGA_EARTH, r)


def air_velocity(r, v):
    """relative to the air: ground's motion + wind"""
    return ground_velocity(r,v) - wind_vector(r)


def msl(h):
    """ellipsoid height -> MSL"""
    return h - GEOID_N_M


def side_axes(direction, pos):
    """two unit vectors perpendicular to direction (0 deg = up)"""
    _, up = geodetic(pos)
    up = np.asarray(up)
    e1 = up - np.dot(up, direction) * direction
    e1 = e1 / np.linalg.norm(e1)
    return e1, np.cross(direction, e1)


def tilted(direction, angle_deg, phase_deg, pos):
    """direction tilted by angle toward phase"""
    e1, e2 = side_axes(direction, pos)
    a, ph = np.radians(angle_deg), np.radians(phase_deg)
    return np.cos(a) * direction + np.sin(a) * (np.cos(ph) * e1 + np.sin(ph) * e2)


def entry_attitude(pos, vel):
    """returns a quaternion that turns body x onto the nose direction (flow + pointing error), and that direction"""
    air_velo = air_velocity(pos, vel)
    air_velo = air_velo/np.linalg.norm(air_velo)
    nose = tilted(air_velo, V.POINTING_ERROR_DEG, V.POINTING_PHASE_DEG, pos)
    x = np.array([1.0, 0.0, 0.0])
    axis = np.cross(x, nose)
    magn = np.linalg.norm(axis)
    sin = magn/(np.linalg.norm(x) * np.linalg.norm(nose))
    cos = np.dot(x, nose)
    theta = np.arctan2(sin, cos)
    if magn < 1e-10:
        if cos > 0:
            return el.Quaternion.identity(), nose
        return el.Quaternion.from_axis_angle(jnp.array([0.0, 0.0, 1.0]), np.pi), nose  # any axis square to x
    return el.Quaternion.from_axis_angle(jnp.asarray(axis), theta), nose



def air_density(h) -> jax.Array:
    """air density at ellipsoid height h"""
    rho = A.density_day(h) if USE_DAY_ATMOSPHERE else A.density(msl(h))
    if DENSITY_FACTOR is not None:
        z_m, factor = DENSITY_FACTOR
        rho = rho * jnp.interp(msl(h), z_m, factor)
    return rho


def pressure(h) -> jax.Array:
    """air pressure at ellipsoid height h"""
    return A.pressure(msl(h))


def geodetic(r):
    """Height above the WGS 84 ellipsoid (m) and the ellipsoid's 'up' (unit normal).
    """
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    p = jnp.sqrt(x**2 + y**2)  # distance from the spin axis
    a, b, e2, ep2 = WGS84_A_M, WGS84_B_M, WGS84_E2, WGS84_EP2
    beta = jnp.arctan2(a * z, b * p)
    lat = jnp.arctan2(z + ep2 * b * jnp.sin(beta) ** 3, p - e2 * a * jnp.cos(beta) ** 3)
    s, c = jnp.sin(lat), jnp.cos(lat)
    h = p * c + z * s - a * jnp.sqrt(1 - e2 * s**2)  # no divide by cos(lat): fine at the poles
    p_safe = jnp.where(p > 0, p, 1.0)  # on the axis itself, up is just +-z
    up = jnp.stack([c * x / p_safe, c * y / p_safe, s], axis=-1)
    return h, up


def lat_lon(r,t):
    """t is seconds since entry state, result is good to about 5m"""
    _, up = geodetic(r)
    lat = jnp.arctan2(up[..., 2], jnp.hypot(up[..., 0], up[..., 1]))
    lon = jnp.arctan2(r[..., 1], r[..., 0]) - (ERA0_RAD + OMEGA_EARTH[2] * t)
    lon = (lon + jnp.pi) % (2 * jnp.pi) - jnp.pi
    return jnp.degrees(lat), jnp.degrees(lon)


def wind_vector(r):
    """wind as a 3-D vector, zero if USE_WINDS is off"""
    h, up = geodetic(r)
    east = jnp.stack([-r[..., 1], r[..., 0], jnp.zeros_like(r[..., 0])], axis=-1)
    east = east / jnp.linalg.norm (east, axis=-1, keepdims=True)

    north = jnp.cross(up, east)
    w_e, w_n = A.wind_en(msl(h))
    return WIND_SCALE * (w_e[..., None] * east + w_n[..., None] * north) if USE_WINDS else jnp.zeros_like(r)

def gravity_accel(r):
    """point mass + J2"""
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    rn = jnp.sqrt(x**2 + y**2 + z**2)
    k = 1.5 * J2_EARTH * MU_EARTH * WGS84_A_M**2 / rn**5
    s = 5 * z**2 / rn**2
    point = -MU_EARTH / rn**3
    return jnp.stack([point * x - k * x * (1 - s),
                      point * y - k * y * (1 - s),
                      point * z - k * z * (3 - s)], axis=-1)


def gravity_potential(r):
    """potential matching gravity_accel"""
    rn = jnp.sqrt(jnp.sum(r**2, axis=-1))
    sin_lat = r[..., 2] / rn
    p2 = (3 * sin_lat**2 - 1) / 2
    return -MU_EARTH / rn * (1 - J2_EARTH * (WGS84_A_M / rn) ** 2 * p2)


def grav(p: el.WorldPos):
    return gravity_accel(p.linear())


def knudsen(h):
    """calculating mean free path of an air molecule at h (h is in meters), returns the Knudsen number"""
    lambda_h = MEAN_FREE_PATH_SL_M * RHO0 / air_density(h)
    Kn = lambda_h / V.DIAMETER_M
    return Kn


def drag_coefficient(speed, h):
    """C_A: mach table bridged to free molecular by knudsen number"""
    mach = speed / A.sound_speed(msl(h))
    ca_continuum = jnp.interp(mach, V.CA_MACH, V.CA_BY_MACH)
    ca = ca_continuum + (V.CA_FREE_MOLECULAR - ca_continuum) * V.bridge_weight(knudsen(h))
    return ca * V.CA_SCALE


def transfer_moment(m_ref, r_cg_to_ref, force):
    """M_cg = M_ref + r x F, r from cg to the reference point"""
    return m_ref + jnp.cross(r_cg_to_ref, force)


def capsule_aero(nose, omega, v_air, h, cg_side=jnp.zeros(3), x_cg=None):
    """force, torque about the cg, alpha"""
    speed = jnp.linalg.norm(v_air)
    v_hat = v_air / jnp.maximum(speed, 1e-9)
    cos_a = jnp.clip(jnp.dot(nose, v_hat), -1.0, 1.0)
    vxn = jnp.cross(v_hat, nose)
    sin_a = jnp.linalg.norm(vxn)
    alpha = jnp.arctan2(sin_a, cos_a)
    safe = jnp.maximum(sin_a, 1e-12)
    e_m = vxn / safe
    e_perp = (v_hat - cos_a * nose) / safe

    mach = speed / A.sound_speed(msl(h))
    kn = knudsen(h)
    q_dyn = 0.5 * air_density(h) * speed**2
    ca = drag_coefficient(speed, h) * V.axial_ratio(alpha, kn)
    cn = V.normal_coefficient(alpha, mach, kn)
    cm_ref = V.moment_coefficient_ref(alpha, mach, kn)

    qs = q_dyn * V.REF_AREA_M2
    force = -qs * (ca * nose + cn * e_perp)
    m_ref = qs * V.DIAMETER_M * cm_ref * e_m
    # cg -> reference point
    x_cg = V.CG_FROM_NOSE_M if x_cg is None else x_cg
    r_cg_to_ref = (x_cg - V.CM_REF_X_D * V.DIAMETER_M) * nose - cg_side
    torque = transfer_moment(m_ref, r_cg_to_ref, force)
    omega_perp = omega - jnp.dot(omega, nose) * nose
    torque = torque + qs * V.DIAMETER_M * V.DIAMETER_M / (2 * jnp.maximum(speed, 1e-9)) * V.CMQ * omega_perp
    return force, torque, alpha


def stagnation_heating(h, speed):
    """sutton-graves heating at the nose (W/m^2)"""
    return V.SUTTON_GRAVES_K * jnp.sqrt(air_density(h) / V.NOSE_RADIUS_M) * speed**3


def cg_from_nose(done):
    """cg moves aft as the front burns off"""
    lost = done * V.ABLATION_MASS_KG
    return V.CG_FROM_NOSE_M + lost * (V.CG_FROM_NOSE_M - V.ABLATION_X_FROM_NOSE_M) / (V.MASS_KG - lost)

def chute(phase, f):
    """parachute drag area, with the fill ramp"""
    cda = jnp.where(phase == DROGUE, V.CDA_DROGUE_M2 * f, 0.0)
    cda = jnp.where(phase == MAIN, V.CDA_DROGUE_M2 * (1 - f) + V.CDA_MAIN_M2 * f, cda)
    return cda

def fill(t: SimTime, t_deploy: DeployTime):
    return jnp.clip((t - t_deploy) / V.FILL_S, 0, 1)


@el.map
def gravity(f: el.Force, p: el.WorldPos, inertia: el.Inertia) -> el.Force:
    """gravity force"""
    g = grav(p)
    return f + el.SpatialForce(linear=g * inertia.mass())


@el.map
def decel_pressure(p: el.WorldPos, a: el.WorldAccel) -> tuple[DecelG, Pressure]:
    """felt deceleration (g) and pressure"""
    g = grav(p)
    a_felt = a.linear() - g  
    p_h = pressure(geodetic(p.linear())[0])
    decel_g = jnp.linalg.norm(a_felt) / G0 
    return decel_g, p_h


def aero_forces(p, v, t, phase, t_deploy, done):
    """capsule aero before the drogue, 3dof drag after, plus chutes"""
    h, _ = geodetic(p.linear())
    v_air = air_velocity(p.linear(), v.linear())
    speed = jnp.linalg.norm(v_air)
    nose = p.angular() @ jnp.array([1.0, 0.0, 0.0])
    cg_side = p.angular() @ jnp.asarray(V.CG_OFFSET_M, dtype=float)  # body -> world
    f_capsule, m_capsule, alpha = capsule_aero(nose, v.angular(), v_air, h, cg_side, cg_from_nose(done))

    rho = air_density(h)
    f_3dof = -0.5 * rho * speed * v_air * drag_coefficient(speed, h) * V.REF_AREA_M2
    f_chute = -0.5 * rho * speed * v_air * chute(phase, fill(t, t_deploy))
    attitude = phase < DROGUE  # ENTRY, ARMED, TIMING
    body = jnp.where(attitude, f_capsule, f_3dof)
    torque = jnp.where(attitude, m_capsule, 0.0)
    flying = phase != LANDED
    return body * flying, f_chute * flying, torque * flying, alpha


@el.map
def aero(f: el.Force, p: el.WorldPos, v: el.WorldVel, t: SimTime,
         phase: Phase, t_deploy: DeployTime, done: Ablated) -> el.Force:
    """aero and chute force on the body"""
    body, chute_force, torque, _ = aero_forces(p, v, t, phase, t_deploy, done)
    return f + el.SpatialForce(linear=body + chute_force, torque=torque)


def to_ecef(t):
    """rotation from our inertial frame to earth-fixed, t since the entry state"""
    return el.Quaternion.from_axis_angle(jnp.array([0.0, 0.0, 1.0]), -(ERA0_RAD + OMEGA_EARTH[2] * t))


@el.map
def display(p: el.WorldPos, v: el.WorldVel, t: SimTime, phase: Phase, t_deploy: DeployTime,
            done: Ablated) -> tuple[EcefPos, AirVelEcef, BodyDragEcef, DrogueDragEcef, MainDragEcef,
                                    RadarTrackEcef, AlphaDeg, SpinDps, HeatingWcm2]:
    """what the editor draws: earth-fixed pose and arrows, radar line, alpha, spin, heating"""
    r = to_ecef(t)
    body, chute_force, _, alpha = aero_forces(p, v, t, phase, t_deploy, done)
    h, _ = geodetic(p.linear())
    v_air = air_velocity(p.linear(), v.linear())
    nose = p.angular() @ jnp.array([1.0, 0.0, 0.0])
    spin = jnp.degrees(jnp.dot(v.angular(), nose))
    heating = stagnation_heating(h, jnp.linalg.norm(v_air)) / 1e4
    pose = el.SpatialTransform(angular=r * p.angular(), linear=r @ p.linear())
    return (pose, r @ v_air, r @ body, r @ (chute_force * (phase == DROGUE)), r @ (chute_force * (phase == MAIN)),
            el.SpatialTransform(linear=radar_point(h)), jnp.degrees(alpha) * (phase < DROGUE), spin, heating)


def radar_point(h):
    """where the radar saw the real capsule at our height (earth-fixed)"""
    z = -msl(h)
    return jnp.stack([jnp.interp(z, -RADAR_MSL_M, RADAR_ECEF_M[:, i]) for i in range(3)])


@el.map
def ablate(p: el.WorldPos, v: el.WorldVel, phase: Phase, done: Ablated) -> tuple[Ablated, el.Inertia]:
    """burn off the heat shield in step with the heating"""
    h, _ = geodetic(p.linear())
    speed = jnp.linalg.norm(air_velocity(p.linear(), v.linear()))
    q = stagnation_heating(h, speed) * (phase < DROGUE)
    done = done + q / V.HEAT_LOAD_J_M2 / SIM_HZ
    mass = V.MASS_KG - done * V.ABLATION_MASS_KG
    return done, el.SpatialInertia(mass, jnp.asarray(V.INERTIA_KGM2, dtype=float),
                                   jnp.asarray(V.INERTIA_OFF_DIAG_KGM2, dtype=float))


@el.map
def ground(f: el.Force, p: el.WorldPos, v: el.WorldVel, inertia: el.Inertia) -> el.Force:
    """ground spring-damper, friction and spin damping"""
    h, up = geodetic(p.linear())  # up: square to the ellipsoid, not r/|r|
    h = h - GROUND_ELLIPSOID_M

    vel = ground_velocity(p.linear(), v.linear())
    v_up = jnp.dot(vel, up)  
    v_side = vel - v_up * up  

    m = inertia.mass()
    w = 2 * jnp.pi * GROUND_HZ

    push = jnp.maximum(0.0, m * (-(w**2) * h - 2 * GROUND_ZETA * w * v_up))
    friction = -GROUND_FRICTION * m * v_side

    spin = -GROUND_SPIN_DAMPING * max(V.INERTIA_KGM2) * (v.angular() - OMEGA_EARTH)  # relative to the ground

    contact = h < 0
    return f + el.SpatialForce(linear=jnp.where(contact, push * up + friction, 0.0),
                               torque=jnp.where(contact, spin, 0.0))


def _tick_key(t, seed):
    """random key for this tick, same every run"""
    return jax.random.fold_in(jax.random.key(seed), jnp.round(t * SIM_HZ).astype(jnp.uint32))


@el.map
def switches(p: el.WorldPos, v: el.WorldVel, a: el.WorldAccel, t: SimTime,
             p_port: PPort) -> tuple[DecelAxial, GswClosed, GswValid, BaroClosed, PPort]:
    """what the g-switch and baroswitch see"""
    q = p.angular()
    nose = q @ jnp.array([1.0, 0.0, 0.0])
    r = q @ jnp.asarray(V.GSW_OFFSET_M, dtype=float)  # body -> world
    decel = SE.axial_decel(a.linear(), grav(p), nose, v.angular(), a.angular(), r) / G0
    felt = decel + VIBRATION_G * jax.random.normal(_tick_key(t, SENSOR_SEED))
    closed = felt > V.G_TRIP_G
    if GSW_STUCK is not None:
        closed = jnp.array(GSW_STUCK == "closed")
    valid = jnp.array(True)
    for t0, t1 in GSW_INVALID:
        valid = valid & ~((t >= t0) & (t < t1))
    port = SE.port_lag(p_port, pressure(geodetic(p.linear())[0]), 1 / SIM_HZ, V.BARO_TAU_S)
    return decel, closed * 1.0, valid * 1.0, (port > V.P_TRIP_PA) * 1.0, port


@el.map
def logger(t: SimTime, decel: DecelAxial, p_port: PPort, hi: AccelHi, lo: AccelLo,
           pres: LogPressure, temp: LogTemp, seq: LogSeq) -> tuple[AccelHi, AccelLo, LogPressure, LogTemp, LogSeq]:
    """synthetic telemetry at its own rates; the flight never reads it"""
    tick = jnp.round(t * SIM_HZ).astype(jnp.uint32)
    k = jax.random.split(_tick_key(t, SENSOR_SEED + 1), 4)
    new_hi = SE.read(decel, V.ACCEL_BIAS_G, V.ACCEL_SIGMA_G, k[0], -V.ACCEL_HI_G, V.ACCEL_HI_G)
    new_lo = SE.read(decel, V.ACCEL_BIAS_G, V.ACCEL_SIGMA_G, k[1], -V.ACCEL_LO_G, V.ACCEL_LO_G)
    new_p = SE.read(p_port, 0.0, V.PRES_SIGMA_PA, k[2], 0.0, jnp.inf)
    new_temp = SE.read(jnp.float64(V.AVIONICS_TEMP_C), 0.0, V.TEMP_SIGMA_C, k[3], -jnp.inf, jnp.inf)
    accel_due = SE.due(tick, V.ACCEL_HZ, SIM_HZ)
    return (jnp.where(accel_due, new_hi, hi), jnp.where(accel_due, new_lo, lo),
            jnp.where(SE.due(tick, V.PRES_HZ, SIM_HZ), new_p, pres),
            jnp.where(SE.due(tick, V.TEMP_HZ, SIM_HZ), new_temp, temp), seq + accel_due)


@el.map
def _sequencer(
    p: el.WorldPos,
    t: SimTime,
    closed: GswClosed,
    valid: GswValid,
    baro: BaroClosed,
    phase: Phase,
    t_armed: TArmed,
    t_fall: TFall,
    t_deploy: DeployTime,
    main_cause: MainCause,
    count: OpenCount,
    requests: Requests,
    locator: LocatorOn,
) -> tuple[Phase, TArmed, TFall, DeployTime, MainCause, OpenCount, Requests, ChuteOpen, DrogueLeft, MainLeft,
           LocatorOn, CdA]:
    """Stardust's parachute sequencer, reading the two switches"""
    h, _ = geodetic(p.linear())
    altitude = h - GROUND_ELLIPSOID_M

    if RESET_S is not None:  # memory wiped; a chute already out stays out
        wipe = (t >= RESET_S) & (t < RESET_S + 0.5 / SIM_HZ) & (phase < DROGUE)
        phase = jnp.where(wipe, ENTRY, phase)
        t_armed, t_fall = jnp.where(wipe, -1.0, t_armed), jnp.where(wipe, -1.0, t_fall)
        count = jnp.where(wipe, 0.0, count)

    closed, valid, baro = closed > 0.5, valid > 0.5, baro > 0.5
    count = SE.debounce(~closed, count, valid)
    arm = (phase == ENTRY) & closed & valid
    start_timer = (phase == ARMED) & (count >= V.DEBOUNCE_N) & (t - t_armed > V.MIN_ARMED_S)
    fire_drogue = (phase == TIMING) & (t - t_fall > V.DROGUE_TIMER_S)  
    main_by_timer = (phase == DROGUE) & (t - t_deploy > V.MAIN_TIMER_S)  
    main_by_baro = (phase == DROGUE) & baro & PRESSURE_VALID
    if FORCED_DROGUE_S is not None:  # reconstruction: ignore the switches
        fire_drogue = (phase < DROGUE) & (t >= FORCED_DROGUE_S)
        fire_main = (phase == DROGUE) & (t >= FORCED_MAIN_S)
        cause = CAUSE_FORCED
    else:
        fire_main = main_by_timer | main_by_baro
        cause = CAUSE_TIMER * main_by_timer + CAUSE_BARO * main_by_baro
    landed = (phase < LANDED) & (altitude < 0)  

    new_phase = jnp.where(arm, ARMED, phase)
    new_phase = jnp.where(start_timer, TIMING, new_phase)
    new_phase = jnp.where(fire_drogue, DROGUE, new_phase)
    new_phase = jnp.where(fire_main, MAIN, new_phase)
    new_phase = jnp.where(landed, LANDED, new_phase)

    new_t_armed = jnp.where(arm, t, t_armed)
    new_t_fall = jnp.where(start_timer, t, t_fall)
    new_t_deploy = jnp.where(fire_drogue | fire_main, t, t_deploy)
    
    new_main_cause = jnp.where(fire_main, cause, main_cause)

    new_requests = requests + fire_drogue + fire_main
    chute_open = (new_phase >= DROGUE) & (fill(t, new_t_deploy) >= 1)
    drogue_left = jnp.where(new_phase == TIMING, V.DROGUE_TIMER_S - (t - new_t_fall), -1.0)
    main_left = jnp.where(new_phase == DROGUE, V.MAIN_TIMER_S - (t - new_t_deploy), -1.0)
    new_locator = jnp.maximum(locator, (new_phase >= MAIN) * 1.0)  # never turns off
    cda = chute(new_phase, fill(t, new_t_deploy))
    return (new_phase, new_t_armed, new_t_fall, new_t_deploy, new_main_cause, count, new_requests,
            chute_open * 1.0, drogue_left, main_left, new_locator, cda)


@el.system
def clock(
    tick: el.Query[el.SimulationTick],
    dt: el.Query[el.SimulationTimeStep],
    q: el.Query[SimTime],
) -> el.Query[SimTime]:
    t = tick[0] * dt[0]
    return q.map(SimTime, lambda _: t)

# ---- World
def build() -> tuple[el.World, el.System]:
    pos, vel = entry_state()
    q0, nose = entry_attitude(pos, vel)
    # spin about the nose + tip-off, world axes
    e1, e2 = side_axes(nose, pos)
    psi = np.radians(V.TIPOFF_PHASE_DEG)
    tipoff = np.radians(V.TIPOFF_RATE_DEG_S) * (np.cos(psi) * e1 + np.sin(psi) * e2)
    spin = V.SPIN_RAD_S * nose + tipoff
    w = el.World()
    w.spawn(
        [
            el.Body(
                world_pos=el.SpatialTransform(angular=q0, linear=jnp.asarray(pos)),
                world_vel=el.SpatialMotion(angular=jnp.asarray(spin), linear=jnp.asarray(vel)),
                inertia=el.SpatialInertia(V.MASS_KG, jnp.asarray(V.INERTIA_KGM2, dtype=float),
                                          jnp.asarray(V.INERTIA_OFF_DIAG_KGM2, dtype=float)),
            ),
            Sequencer(),
            Sensors(),
            Ablation(),
            Display(ecef_pos=el.SpatialTransform(angular=to_ecef(0.0) * q0, linear=to_ecef(0.0) @ jnp.asarray(pos)),
                    air_vel_ecef=to_ecef(0.0) @ air_velocity(jnp.asarray(pos), jnp.asarray(vel)),
                    radar_track_ecef=el.SpatialTransform(linear=radar_point(geodetic(jnp.asarray(pos))[0])),
                    spin_dps=jnp.float64(np.degrees(spin @ nose))),
        ],
        name="capsule"
    )
    systems = gravity | aero | ground
    system = (
        clock
        | el.six_dof(sys=systems, integrator=el.Integrator.Rk4)
        | decel_pressure
        | ablate
        | switches
        | logger
        | _sequencer
        | display
    )
    return w, system


def run(t_end_s: float):
    """run headless, returns the history"""
    w, system = build()
    ticks = int(round(t_end_s * SIM_HZ))
    ex = w.build(system, simulation_rate=SIM_HZ, max_ticks=ticks)
    ex.run(ticks)
    return ex.history(["capsule.world_pos", 
                       "capsule.world_vel", 
                       "capsule.sim_time", 
                       "capsule.pressure",
                       "capsule.decel_g",
                       "capsule.phase",
                       "capsule.t_armed",
                       "capsule.t_fall",
                       "capsule.deploy_time",
                       "capsule.main_cause",
                       "capsule.decel_axial",
                       "capsule.gsw_closed",
                       "capsule.gsw_valid",
                       "capsule.baro_closed",
                       "capsule.p_port",
                       "capsule.open_count",
                       "capsule.requests",
                       "capsule.chute_open",
                       "capsule.drogue_s_left",
                       "capsule.main_s_left",
                       "capsule.log_accel_hi",
                       "capsule.log_accel_lo",
                       "capsule.log_pressure",
                       "capsule.log_temp",
                       "capsule.log_seq",
                       "capsule.locator_on",
                       "capsule.cda_m2",
                       "capsule.weather_version",
                       "capsule.ablated",
                       "capsule.inertia",
                       ],)
