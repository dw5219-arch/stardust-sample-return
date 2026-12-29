# revised_10k

10000 runs of `revised`, the balloon forecast, paired with pre_entry_10k (same seed, only the case differs). Every dispersion in dispersions.SCALARS, including C_mq and ablation.

    uv run ~/.cargo/bin/elodin monte-carlo sample mc/revised_10k/spec.toml -o mc/revised_10k/plan.csv
    uv run ~/.cargo/bin/elodin monte-carlo run stardust_sim/mc_sim.py \
        --campaign mc/campaign.toml --plan mc/revised_10k/plan.csv --out mc/out/revised_10k
