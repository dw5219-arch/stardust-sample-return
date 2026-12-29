# pre_entry_10k

10000 runs of `pre_entry`, the pre-entry forecast, paired with revised_10k (same seed, only the case differs). Every dispersion in dispersions.SCALARS, including C_mq and ablation.

    uv run ~/.cargo/bin/elodin monte-carlo sample mc/pre_entry_10k/spec.toml -o mc/pre_entry_10k/plan.csv
    uv run ~/.cargo/bin/elodin monte-carlo run stardust_sim/mc_sim.py \
        --campaign mc/campaign.toml --plan mc/pre_entry_10k/plan.csv --out mc/out/pre_entry_10k
