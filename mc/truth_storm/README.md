# truth_storm: the storm truth cloud for the recovery exercise

The revised weather (E-2 h balloon winds, two-scale density) with spec seed 3, so its landings are
independent of mc/out/revised_2scale (seed 2), which builds the revised search area. Scoring a
search area against the same landings that built it would flatter it. stardust_sim/recovery.py
scores the pre-entry and revised search areas against this cloud.

    uv run ~/.cargo/bin/elodin monte-carlo run stardust_sim/mc_sim.py \
        --campaign mc/campaign.toml --spec mc/truth_storm/spec.toml --out mc/out/truth_storm
