# truth_weakened_table2

mc/truth_weakened_att/plan.csv + the same mass columns as truth_storm_table2,
so the two stay twins that differ only in wind strength.

    uv run ~/.cargo/bin/elodin monte-carlo run stardust_sim/mc_sim.py \
        --campaign mc/campaign.toml --plan mc/truth_weakened_table2/plan.csv --out mc/out/truth_weakened_table2
