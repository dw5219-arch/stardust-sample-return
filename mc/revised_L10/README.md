# revised_L10: density correlation length 10 km (sensitivity campaign)

plan.csv is mc/out/revised/plan.csv (the revised Table 2 campaign, spec seed 2) with one column
added, `param.correlation_length_m = 10000`. Every run has the same seed and z values as its 5 km
twin, so the two campaigns differ only in L. (A spec.toml can't do this: Elodin sorts variable
names, so a new variable shifts every later random draw.)

Run from the repo root:

    uv run ~/.cargo/bin/elodin monte-carlo run stardust_sim/mc_sim.py \
        --campaign mc/campaign.toml --plan mc/revised_L10/plan.csv --out mc/out/revised_L10

Since 2026-12-23 the density model defaults to two-scale; plan.csv now also carries
`param.density_model = single`, so rerunning it repeats this single-scale L = 10 km campaign.
