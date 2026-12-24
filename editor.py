"""open a case in the Elodin editor

    elodin editor editor.py --addr [::]:2250
    STARDUST_CASE=pre_entry elodin editor editor.py --addr [::]:2250

2250 so an editor already open on 2240 doesn't block it. Rearrange the layout and save it as
editor.kdl to make it the default.
"""

import os
from pathlib import Path

from elodin import ui

from stardust_sim import atmosphere as A
from stardust_sim import scenario as S
from stardust_sim import vehicle as V
from stardust_sim import world as W
from stardust_sim.run import CASES

case = os.environ.get("STARDUST_CASE", "revised")
world, atmosphere, _ = CASES[case]

layout = ui.schematic(
    ui.hsplit(
        # camera 4 m off the capsule, looking at it
        ui.viewport(
            name="Capsule",
            pos="capsule.world_pos + (0,0,0,0, 4.0,4.0,2.0)",
            look_at="capsule.world_pos",
            show_grid=True,
        ),
        ui.vsplit(
            ui.graph("capsule.decel_g, capsule.decel_axial, capsule.gsw_closed",
                     name="G-switch: decel (g), axial (g), closed"),
            ui.graph("capsule.log_accel_hi, capsule.log_accel_lo", name="Logger accel, 50 g and 16 g (simulated)"),
            ui.graph("capsule.p_port, capsule.baro_closed", name="Baroswitch: port pressure (Pa), closed"),
            ui.graph("capsule.phase", name="Phase (0 entry, 1 armed, 2 timing, 3 drogue, 4 main, 5 landed)"),
            ui.graph("capsule.drogue_s_left, capsule.main_s_left", name="Timers left (s)"),
        ),
    ),
    # the capsule: nose arrow in body axes, velocity arrow, flight path
    ui.vector_arrow("(1.0, 0.0, 0.0)", origin="capsule.world_pos", name="nose", body_frame=True,
                    color=ui.color(230, 230, 230)),
    ui.vector_arrow("capsule.world_vel[3],capsule.world_vel[4],capsule.world_vel[5]",
                    origin="capsule.world_pos", name="velocity", normalize=True, color=ui.color(244, 114, 48)),
    ui.object_3d("capsule.world_pos", mesh=ui.sphere(radius=0.4, color=ui.color(200, 200, 210))),
    ui.line_3d("capsule.world_pos", line_width=2.0),
)

with (S.override(W, **{**S.BASE_WORLD, **world}), S.override(V, **S.BASE_VEHICLE),
      S.override(A, **{**S.BASE_ATMOSPHERE, **atmosphere})):
    w, system = W.build()
    w.schematic(layout, path=str(Path(__file__).with_name("editor.kdl")))
    w.run(system, simulation_rate=W.SIM_HZ, max_ticks=int(round(S.T_END_S * W.SIM_HZ)))
