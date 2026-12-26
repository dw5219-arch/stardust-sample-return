# revised_table2

mc/revised_att/plan.csv + 10 mass-property z columns (LHS normals, seed 202).
Same weather, base and attitude z as revised_att; adds the ops Table 2 mass properties and roll rate,
and the code now uses Table 2's separation errors (0.56 deg, 2.83 deg/s uniform).

    uv run ~/.cargo/bin/elodin monte-carlo run stardust_sim/mc_sim.py \
        --campaign mc/campaign.toml --plan mc/revised_table2/plan.csv --out mc/out/revised_table2
