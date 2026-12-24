# truth_storm_att

mc/out/truth_storm/plan.csv + 4 attitude z columns (LHS normals, seed 103).
Paired with truth_storm: same weather and base z, only attitude differs.

    uv run ~/.cargo/bin/elodin monte-carlo run stardust_sim/mc_sim.py \
        --campaign mc/campaign.toml --plan mc/truth_storm_att/plan.csv --out mc/out/truth_storm_att
