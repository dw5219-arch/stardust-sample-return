# pre_entry_att

mc/pre_entry_2scale/plan.csv + 4 attitude z columns (LHS normals, seed 101).
Paired with pre_entry_2scale: same weather and base z, only attitude differs.

    uv run ~/.cargo/bin/elodin monte-carlo run stardust_sim/mc_sim.py \
        --campaign mc/campaign.toml --plan mc/pre_entry_att/plan.csv --out mc/out/pre_entry_att
