# truth_weakened_2k

2000 runs of `weakened`, the weakened truth: the storm at half strength, on its own seed. Every dispersion in dispersions.SCALARS, including C_mq and ablation.

    uv run ~/.cargo/bin/elodin monte-carlo sample mc/truth_weakened_2k/spec.toml -o mc/truth_weakened_2k/plan.csv
    uv run ~/.cargo/bin/elodin monte-carlo run stardust_sim/mc_sim.py \
        --campaign mc/campaign.toml --plan mc/truth_weakened_2k/plan.csv --out mc/out/truth_weakened_2k
