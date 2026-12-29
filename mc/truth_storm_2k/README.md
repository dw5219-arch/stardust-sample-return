# truth_storm_2k

2000 runs of `revised`, the storm truth: revised weather on its own seed, so it can grade the forecasts. Every dispersion in dispersions.SCALARS, including C_mq and ablation.

    uv run ~/.cargo/bin/elodin monte-carlo sample mc/truth_storm_2k/spec.toml -o mc/truth_storm_2k/plan.csv
    uv run ~/.cargo/bin/elodin monte-carlo run stardust_sim/mc_sim.py \
        --campaign mc/campaign.toml --plan mc/truth_storm_2k/plan.csv --out mc/out/truth_storm_2k
