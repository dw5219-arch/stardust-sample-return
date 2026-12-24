# pre_entry_2scale: two-scale density (GRAM large + small scale), paired with the pre_entry campaign

plan.csv is mc/out/pre_entry/plan.csv (the pre_entry Table 2 campaign, single-scale 5 km
density) with one column added, `param.density_model = two_scale`. Every run has the same
seed and scalar z values and winds as its single-scale twin, and its density's small-scale
part is built from the same random draws, so the two campaigns differ only in the density
model (see stardust_sim/dispersions.py).

Run from the repo root:

    uv run ~/.cargo/bin/elodin monte-carlo run stardust_sim/mc_sim.py \
        --campaign mc/campaign.toml --plan mc/pre_entry_2scale/plan.csv --out mc/out/pre_entry_2scale

Note: two_scale is now the default, so rerunning mc/pre_entry/spec.toml would also fly two-scale; the
results in mc/out/pre_entry (2026-12-22) are single-scale.
