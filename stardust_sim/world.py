"""The Elodin world for the Stardust sample return capsule. Step 2: gravity and drag.

Run the self-check:  uv run python -m stardust_sim.world
"""

import elodin as el
import jax
import jax.numpy as jnp
import numpy as np

# ---- Earth -------------------------------------------------------------------------------------
MU_EARTH = 3.986004418e14  # m^3/s^2: G times Earth's mass (WGS 84)
R_EARTH = 6_371_000.0  # m: mean radius. Later: the WGS 84 ellipsoid under Utah
RHO0 = 1.225  # kg/m^3: air density at sea level
SCALE_HEIGHT_M = 7200.0  # m: density falls by a factor of e every scale height

# ---- Capsule -----------------------------------------------------------------------------------
MASS_KG = 45.8  # commonly quoted entry mass; to be sourced in vehicle.py
C_D = 1.5  # hypersonic drag coefficient, approximate for now
A = 0.516  # m^2: frontal area, pi * (0.81 m / 2)^2
# PLACEHOLDER (kg m^2, body x, y, z; z = symmetry axis). Gravity makes no torque, so these
# do not affect anything yet. They become real when spin and aerodynamics arrive.
INERTIA_KGM2 = (1.9, 1.9, 2.4)

# ---- Entry interface: where the simulation starts ------------------------------------------------
ENTRY_ALT_M = 125_000.0  # m above R_EARTH
ENTRY_SPEED_MPS = 12_900.0  # m/s, inertial
ENTRY_FPA_DEG = -8.2  # flight-path angle: velocity's tilt below the local horizontal

SIM_HZ = 100.0  # ticks per second. RK4 at 100 Hz is far more than gravity alone needs


def entry_state() -> tuple[np.ndarray, np.ndarray]:
    """Position and velocity at entry point"""
    r = R_EARTH + ENTRY_ALT_M
    fpa = np.radians(ENTRY_FPA_DEG)
    pos = np.array([r, 0.0, 0.0])
    # +x is "up" here (away from Earth's center) and +y is "forward along the horizon"
    vel = ENTRY_SPEED_MPS * np.array([np.sin(fpa), np.cos(fpa), 0.0])
    return pos, vel


# ---- Systems -----------------------------------------------------------------------------------
@el.map
def gravity(f: el.Force, p: el.WorldPos, inertia: el.Inertia) -> el.Force:
    """F = -GM m r / |r|^3"""
    r = p.linear()  
    r_norm = jnp.linalg.norm(r)
    g = -MU_EARTH * r / r_norm**3  
    return f + el.SpatialForce(linear=g * inertia.mass())


def air_density(h) -> jax.Array:
    """rho(h) = rho0 * exp(-h / H)"""
    return RHO0 * jnp.exp(-h / SCALE_HEIGHT_M)

@el.map
def drag(f: el.Force, p: el.WorldPos, v: el.WorldVel) -> el.Force:
    """-(1/2)p|v|^2 * C_D * A * vhat"""

    h = jnp.linalg.norm(p.linear()) - R_EARTH
    rho = air_density(h)
    return f + el.SpatialForce(linear=(-0.5) * rho * 
                               jnp.linalg.norm(v.linear()) * v.linear() * C_D * A)


# ---- World -------------------------------------------------------------------------------------
def build() -> tuple[el.World, el.System]:
    pos, vel = entry_state()
    w = el.World()
    w.spawn(
        el.Body(
            world_pos=el.SpatialTransform(linear=jnp.asarray(pos)),
            world_vel=el.SpatialMotion(linear=jnp.asarray(vel)),
            inertia=el.SpatialInertia(MASS_KG, jnp.asarray(INERTIA_KGM2)),
        ),
        name="capsule",
    )
    systems = gravity | drag
    system = el.six_dof(sys=systems, integrator=el.Integrator.Rk4)
    return w, system


def run(t_end_s: float):
    """Run headless for t_end_s seconds; returns Elodin's history as a polars table."""
    w, system = build()
    ticks = int(round(t_end_s * SIM_HZ))
    ex = w.build(system, simulation_rate=SIM_HZ, max_ticks=ticks)
    ex.run(ticks)
    return ex.history(["capsule.world_pos", "capsule.world_vel"])


# ---- Self-check: gravity + drag ------------------------------------------------------------------
G0 = 9.80665  # m/s^2: one "g", only for printing decelerations


def _check(t_end_s: float = 900.0) -> None:
    df = run(t_end_s)
    pos = np.asarray(df["capsule.world_pos"].to_list(), dtype=float)[:, 4:7]
    vel = np.asarray(df["capsule.world_vel"].to_list(), dtype=float)[:, 3:6]
    t = np.arange(len(pos)) / SIM_HZ
    r = np.linalg.norm(pos, axis=1)  # distance from Earth's center, every row
    v = np.linalg.norm(vel, axis=1)  # speed, every row

    # Step 0: keep only the rows before the capsule reaches the ground (there is no ground yet)
    alt = r - R_EARTH
    below = alt < 0
    if not below.any():
        print(f"Never reached the ground in {t_end_s:.0f} s, increase t_end_s")
        return
    land = int(np.argmax(below))  # first underground row
    t, pos, vel, r, v, alt = t[:land], pos[:land], vel[:land], r[:land], v[:land], alt[:land]
    print(f"Simulated {t_end_s:.0f} s at {SIM_HZ:.0f} Hz; reached the ground after {t[-1]:.1f} s")

    # Check 1: drag can only remove energy, so energy per kg must never go up
    E = v**2 / 2 - MU_EARTH / r
    rises = np.diff(E) > 1e-9 * abs(E[0])  # tiny tolerance for rounding
    if rises.any():
        j = int(np.argmax(rises))
        print(f"Check 1 FAIL: energy rose at t = {t[j]:.2f} s (drag pushing forward? sign error)")
    else:
        print(f"Check 1 ok:   energy only fell, {E[0] / 1e6:.1f} -> {E[-1] / 1e6:.1f} MJ/kg")

    # Check 2: the drag the sim applied (total acceleration minus gravity) vs. the formula
    a_total = np.gradient(vel, t, axis=0)  # dv/dt, every row
    a_gravity = -MU_EARTH * pos / r[:, None] ** 3
    a_drag = np.linalg.norm(a_total - a_gravity, axis=1)
    rho = np.asarray(air_density(alt))
    a_expected = 0.5 * rho * v**2 * C_D * A / MASS_KG
    worst = np.max(np.abs(a_drag - a_expected)) / a_expected.max()
    ok = "ok:  " if worst < 0.01 else "FAIL:"
    print(f"Check 2 {ok} sim drag vs. formula differ by at most {worst:.3%} of the peak")

    # Check 3: peak deceleration vs. the Allen-Eggers straight-line estimate (ballpark only)
    i = int(np.argmax(a_drag))
    beta = MASS_KG / (C_D * A)  # ballistic coefficient, kg/m^2
    s = np.sin(np.radians(abs(ENTRY_FPA_DEG)))
    a_ae = ENTRY_SPEED_MPS**2 * s / (2 * SCALE_HEIGHT_M * np.e)
    v_ae = ENTRY_SPEED_MPS * np.exp(-0.5)
    h_ae = SCALE_HEIGHT_M * np.log(RHO0 * SCALE_HEIGHT_M / (beta * s))
    print(
        f"Check 3:      peak {a_drag[i] / G0:.1f} g at {alt[i] / 1e3:.1f} km, "
        f"{v[i] / 1e3:.2f} km/s, t = {t[i]:.1f} s"
    )
    print(
        f"  Allen-Eggers: {a_ae / G0:.1f} g at {h_ae / 1e3:.1f} km, {v_ae / 1e3:.2f} km/s "
        "(ignores gravity and Earth's curve, so expect the same ballpark, not a match)"
    )

    # Check 4: near the ground, drag should balance weight (terminal speed)
    g_local = MU_EARTH / r[-1] ** 2
    v_term = np.sqrt(2 * MASS_KG * g_local / (rho[-1] * C_D * A))
    off = v[-1] / v_term - 1
    ok = "ok:  " if abs(off) < 0.05 else "FAIL:"
    print(
        f"Check 4 {ok} touchdown at {v[-1]:.1f} m/s, terminal speed {v_term:.1f} m/s ({off:+.1%})"
    )


if __name__ == "__main__":
    _check()
