# truth_weakened_att

mc/truth_weakened/plan.csv + the same attitude columns as truth_storm_att,
so the two stay twins that differ only in wind strength.

    uv run ~/.cargo/bin/elodin monte-carlo run stardust_sim/mc_sim.py \
        --campaign mc/campaign.toml --plan mc/truth_weakened_att/plan.csv --out mc/out/truth_weakened_att
