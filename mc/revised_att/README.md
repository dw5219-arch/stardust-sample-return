# revised_att

mc/revised_2scale/plan.csv + 4 attitude z columns (LHS normals, seed 102).
Paired with revised_2scale: same weather and base z, only attitude differs.

    uv run ~/.cargo/bin/elodin monte-carlo run stardust_sim/mc_sim.py \
        --campaign mc/campaign.toml --plan mc/revised_att/plan.csv --out mc/out/revised_att
