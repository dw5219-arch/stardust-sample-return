"""open a case in the Elodin editor

    elodin editor editor.py --addr '[::]:2250'
    STARDUST_CASE=pre_entry elodin editor editor.py --addr '[::]:2250'
    STARDUST_NIGHT=1 elodin editor editor.py --addr '[::]:2250'
"""

import os
from datetime import datetime, timezone
from pathlib import Path

import elodin as el
import numpy as np
from elodin import ui
from elodin.geodesy import enu_basis, geodetic_to_ecef
from elodin.ui.expr import Expr

from stardust_sim import atmosphere as A
from stardust_sim import scenario as S
from stardust_sim import vehicle as V
from stardust_sim import world as W
from stardust_sim.check import TARGET_LAT_DEG, TARGET_LON_DEG
from stardust_sim.run import CASES

case = os.environ.get("STARDUST_CASE", "revised")
world, atmosphere, _ = CASES[case]
night = os.environ.get("STARDUST_NIGHT") == "1"  # the real sky: ~3 a.m. in Utah
entry_us = int(datetime.fromisoformat(W.ENTRY_UTC).replace(tzinfo=timezone.utc).timestamp() * 1e6)


def vec(v):
    return "(%.4f, %.4f, %.4f)" % tuple(v)


# Expr brackets every operation; the editor has no operator precedence
pos, vel = Expr("capsule.world_pos"), Expr("capsule.world_vel")
x, y, z = pos[4], pos[5], pos[6]
w_e = "%.12f" % float(W.OMEGA_EARTH[2])
vx, vy, vz = vel[3] + w_e * y, vel[4] - w_e * x, vel[5]
SPEED = ((vx * vx + vy * vy + vz * vz).sqrt() / 1000.0)
air = Expr("capsule.air_vel_ecef")
REL_WIND = "(%s, %s, %s)" % (air[0] * -1.0, air[1] * -1.0, air[2] * -1.0)  # the air going past


q = Expr("capsule.heating_w_cm2")
GLOW = q / 1200.0
HOT = (q.sqrt().sqrt() * 665.33 - 2500.0) / 1000.0
# seen in the editor: emitter positions land mirrored in x (nose at -x), directions don't
NOSE, AFT = (-float(V.CG_FROM_NOSE_M), 0.0, 0.0), (-1.0, 0.0, 0.0)

# geocentric radius at the target, plus the ground: ~0.5 km low at entry, within 30 m below 30 km
lat, lon = np.radians(TARGET_LAT_DEG), np.radians(TARGET_LON_DEG)
a, b = W.WGS84_A_M, W.WGS84_B_M
r_target = np.sqrt(((a * a * np.cos(lat)) ** 2 + (b * b * np.sin(lat)) ** 2)
                   / ((a * np.cos(lat)) ** 2 + (b * np.sin(lat)) ** 2))
HEIGHT = ((x * x + y * y + z * z).sqrt() - "%.1f" % (r_target + W.GROUND_ELLIPSOID_M)) / 1000.0

# side camera, worked out in our inertial frame and turned earth-fixed at the entry
th = -W.ERA0_RAD
to_ecef = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]])
up = W.ENTRY_POS_M / np.linalg.norm(W.ENTRY_POS_M)
side = np.cross(W.ENTRY_VEL_MPS, W.ENTRY_POS_M)
side /= np.linalg.norm(side)
up = to_ecef @ up


east, north, local_up = np.asarray(enu_basis(lat, lon))
target = np.asarray(geodetic_to_ecef(lat, lon, W.GROUND_ELLIPSOID_M))
above = target + 60e3 * local_up

# height measured from the landing site, high enough to clear the editor's terrain (1-3 m above our ground)
flat = to_ecef @ side
flat -= (flat @ local_up) * local_up
cam = 5.0 * flat / np.linalg.norm(flat) + 4.0 * local_up
# drawn 2 m up: the editor's terrain runs ~1.5 m above our flat ground where the nominal lands (it varies by a
# few m across the ellipses), and the sim puts the capsule's center on the ground
LIFT_M = 2.0
CAPSULE = "capsule.ecef_pos + (0,0,0,0, %.3f,%.3f,%.3f)" % tuple(LIFT_M * local_up)


sun = np.cos(np.radians(40.0)) * (np.sin(np.radians(30.0)) * east - np.cos(np.radians(30.0)) * north) \
    + np.sin(np.radians(40.0)) * local_up


def graph(eql, name, **kw):
    return ui.graph(eql, name=name, colors=["white"], **kw)


layout = ui.schematic(
    ui.hsplit(
        ui.vsplit(
            ui.viewport(
                name="Capsule: yellow = nose, cyan = relative wind, orange = aero force",
                pos="capsule.ecef_pos + (0,0,0,0, %.3f,%.3f,%.3f)" % tuple(cam + LIFT_M * local_up),
                look_at=CAPSULE,
                up=vec(up),
                active=True,
                cinematic=True,  
                show_view_cube=True,  
                share=0.55,
            ),
            ui.viewport(
                name="Ground forecast: tan = pre-entry, blue = revised, cyan box = recovery area",
                pos="(0,0,0,1, %.1f,%.1f,%.1f)" % tuple(above),
                look_at="(0,0,0,1, %.1f,%.1f,%.1f)" % tuple(target),
                up=vec(north),
                show_view_cube=False,
                share=0.45,
            ),
            share=0.45,
        ),
        ui.vsplit(
            ui.hsplit(
                graph(str(HEIGHT), "Height above ground (km), entry runs off the top",
                      auto_y_range=False, y_min=0.0, y_max=40.0),
                graph(str(SPEED), "Ground speed (km/s)"),
            ),
            ui.hsplit(
                ui.graph("capsule.decel_g, capsule.log_accel_hi, capsule.log_accel_lo",
                         name="Decel (g): true, logger 50 g, logger 16 g"),
                ui.graph("capsule.pressure / 1000.0, capsule.p_port / 1000.0",
                         name="Pressure (kPa): outside, baroswitch port"),
            ),
            ui.hsplit(
                graph("capsule.alpha_deg", "Angle of attack (deg), until the drogue"),
                graph("capsule.spin_dps / 6.0", "Spin rate (rpm)"),
            ),
            ui.hsplit(
                graph("capsule.heating_w_cm2", "Nose heating (W/cm^2)"),
                graph("capsule.cda_m2", "Chute drag area (m^2)"),
            ),
            ui.hsplit(
                ui.graph("capsule.phase, capsule.gsw_closed, capsule.baro_closed, capsule.locator_on",
                         name="Phase 0-5, g-switch, baroswitch, locator", auto_y_range=False, y_min=-0.3, y_max=5.3),
                ui.graph("capsule.drogue_s_left, capsule.main_s_left", name="Timers left (s): drogue, main"),
            ),
            share=0.55,
        ),
    ),
    ui.object_3d(CAPSULE, mesh=ui.glb("capsule.glb"), thrusters=[
        ui.thruster(str(GLOW), NOSE, name="wake", direction=AFT, body_frame=True,
                    effect="effects/stardust/wake.effect", extra_effects=["effects/stardust/shock_glow.effect"],
                    light=ui.thruster_light(color=(1.0, 0.55, 0.25), intensity=1000000.0, range=8.0, offset=0.6)),
        ui.thruster(str(HOT), NOSE, name="hot core", direction=AFT, body_frame=True,
                    effect="effects/stardust/hot_core.effect"),
    ]),
    ui.vector_arrow("(1.0, 0.0, 0.0)", origin=CAPSULE, name="nose", body_frame=True, show_name=False,
                    scale=1.2, thickness=0.15, color=ui.color(250, 204, 21)),
    ui.vector_arrow(REL_WIND, origin=CAPSULE, name="relative wind", normalize=True, show_name=False,
                    scale=1.2, thickness=0.15, color=ui.color(80, 200, 255)),
    ui.vector_arrow("capsule.aero_force_ecef", origin=CAPSULE, name="aero force", normalize=True,
                    show_name=False, scale=1.2, thickness=0.15, color=ui.color(244, 114, 48)),
    ui.line_3d(CAPSULE, line_width=2.0),
    coordinate=ui.coordinate(frame="ECEF", lat=TARGET_LAT_DEG, lon=round(TARGET_LON_DEG, 6), alt=W.GROUND_ELLIPSOID_M),
    terrain=el.Terrain.aerial(),
    map_overlays=[ui.map_overlay("overlays/forecast.json")],
    environment=ui.environment(sun=ui.sun() if night else ui.sun(direction=tuple(float(c) for c in sun)),
                               ambient=0.05 if night else 0.3, earth=ui.earth()),
)

with (S.override(W, **{**S.BASE_WORLD, **world}), S.override(V, **S.BASE_VEHICLE),
      S.override(A, **{**S.BASE_ATMOSPHERE, **atmosphere})):
    w, system = W.build()
    w.schematic(layout, path=str(Path(__file__).with_name("editor.kdl")))
    w.run(system, simulation_rate=W.SIM_HZ, max_ticks=int(round(S.T_END_S * W.SIM_HZ)), start_timestamp=entry_us)
