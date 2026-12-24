# truth_weakened: the "storm weakened" truth cloud, paired with truth_storm

plan.csv is mc/out/truth_storm/plan.csv with `param.case` changed from `revised` to `weakened`
(balloon winds x dispersions.WEAKENED_WIND_SCALE = 0.5). Every run has the same seed, scalar z
values and density profiles as its truth_storm twin, so the two differ only in wind strength.
It brackets the balloon's age: the ops paper says the winds subsided after it flew.

Made after truth_storm finishes (the plan comes from its output), then run from the repo root:

    uv run ~/.cargo/bin/elodin monte-carlo run stardust_sim/mc_sim.py \
        --campaign mc/campaign.toml --plan mc/truth_weakened/plan.csv --out mc/out/truth_weakened
