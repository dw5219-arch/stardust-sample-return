"""one monte carlo run, launched by elodin's campaign runner

    elodin monte-carlo run stardust_sim/mc_sim.py --campaign mc/campaign.toml --spec mc/smoke/spec.toml --out mc/out/smoke
"""
import pathlib
import sys
import time

# runner starts this as a plain script
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import elodin as el  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from stardust_sim import world as W  # noqa: E402
from stardust_sim import dispersions as D  # noqa: E402
from stardust_sim import attitude as AT  # noqa: E402
from stardust_sim.scenario import summarize  # noqa: E402

mc = el.monte_carlo

# inputs: scalars as z, profiles from a seed
PARAMS = mc.params_spec(
    case=mc.Param(str, default="pre_entry"),
    profile_seed=mc.Param(float, default=0.0, min=0.0, max=1e9),  # floored to an int below
    correlation_length_m=mc.Param(float, default=D.CORRELATION_LENGTH_M, min=500.0, max=1e6),
    density_model=mc.Param(str, default=D.DENSITY_MODEL),
    **{f"z_{name}": mc.Param(float, default=0.0, min=-6.0, max=6.0) for name in D.SCALARS},
)

p = mc.params(PARAMS)
case = str(p.get("case", "pre_entry"))
profile_seed = int(float(p.get("profile_seed", 0.0)))  # spec "uniform" draws floats; seeds are ints
z = {name: float(p.get(f"z_{name}", 0.0)) for name in D.SCALARS}
length_m = float(p.get("correlation_length_m", D.CORRELATION_LENGTH_M))
density_model = str(p.get("density_model", D.DENSITY_MODEL))
settings = D.sample(profile_seed, case, z, length_m=length_m, density_model=density_model)

# record what summarize() needs each tick
RECORDED = ["world_pos", "world_vel", "sim_time", "decel_g", "phase", "main_cause"]
ATTITUDE_KEYS = ["alpha_entry", "alpha_thin_max", "alpha_heating", "alpha_drogue",
                 "pass_entry", "pass_heating", "pass_drogue"]
rows: dict[str, list] = {name: [] for name in RECORDED}
done = False
# long enough for a high baroswitch
T_MAX_S = 1300.0
MAX_TICKS = int(round(T_MAX_S * W.SIM_HZ))
t_wall = time.perf_counter()


def report() -> None:
    """recorded rows -> results row"""
    df = pl.DataFrame({f"capsule.{name}": np.asarray(rows[name], dtype=float) for name in RECORDED})
    out = summarize(df)
    if "drogue_t" in out:  # grade() needs the drogue
        g = AT.grade(AT.channels(df))
        out.update({k: g[k] for k in ATTITUDE_KEYS})
    bands = out.pop("drift_bands", [])
    for i, (e, n) in enumerate(bands):
        out[f"drift{i}_e_km"], out[f"drift{i}_n_km"] = e, n
    out = {k: (v if isinstance(v, (bool, str)) else float(v)) for k, v in out.items()}
    mc.result(case=case, profile_seed=profile_seed, correlation_length_m=length_m, density_model=density_model,
              wall_s=time.perf_counter() - t_wall, **out)


def post_step(tick: int, ctx: el.StepContext) -> None:
    global done
    if done:
        return
    for name in RECORDED:
        value = np.array(ctx.read_component(f"capsule.{name}"), dtype=float)  # always 1-D
        rows[name].append(value[0] if value.size == 1 else value)  # scalars as plain numbers
    landed = rows["phase"][-1] >= W.LANDED
    if landed or tick >= MAX_TICKS - 1:
        done = True
        report()


with D.applied(settings):
    w, system = W.build()
    w.run(
        system,
        simulation_rate=W.SIM_HZ,
        max_ticks=MAX_TICKS,
        db_path=p.db_path,
        post_step=post_step,
        is_canceled=lambda: done,
        interactive=False,
    )
