"""post_run hook: grades one run from its result.json"""
from __future__ import annotations

import json
import math
from pathlib import Path

PEAK_G_MAX = 40.0
DROGUE_MACH = (1.2, 1.6)
ALPHA_MAX_DEG = {"alpha_entry": 10.0, "alpha_heating": 10.0, "alpha_drogue": 30.0}


def post_run(ctx):
    path = Path(ctx.run_dir) / "result.json"
    try:
        result = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        result = {}
    num = lambda k: float(result.get(k, math.nan))  # noqa: E731  missing -> NaN -> fails checks
    valid = bool(result.get("landed")) and math.isfinite(num("e_km")) and math.isfinite(num("n_km"))
    # old runs have no alpha: graded on g and mach only
    attitude_ok = all(num(k) < limit for k, limit in ALPHA_MAX_DEG.items() if k in result)
    passed = (valid and num("peak_g") < PEAK_G_MAX
              and DROGUE_MACH[0] <= num("drogue_mach") <= DROGUE_MACH[1] and attitude_ok)
    return {**result, "valid": valid, "pass": passed}  # ours last, so they win
