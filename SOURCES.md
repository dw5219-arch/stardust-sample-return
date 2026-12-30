# Sources

Every number the sim uses comes from one of the papers below, or is marked as an assumption at the
end. Pages are PDF pages of the NTRS downloads.

## Papers and data

| Short name | Document | Used for |
|---|---|---|
| Primer | [elodin#1096](https://github.com/elodin-sys/elodin/issues/1096) | Brief, entry state, checkpoints, 3 g proxy values, 11-row balloon table, acceptance tests |
| Ops paper | Entry, descent and landing operations analysis for the Stardust capsule, [NTRS 20060028186](https://ntrs.nasa.gov/citations/20060028186) | Requirements (p. 3), dispersion Table 2 (p. 5), balloon and GRAM winds and density spread (p. 6), footprint Table 3 (p. 8), forecasts Fig. 10 and text (p. 9) |
| Ops journal version | [NTRS 20090004445](https://ntrs.nasa.gov/citations/20090004445) | 6DOF through drogue, then 3DOF (p. 9); Table 2 separation and mass-property 3σ (p. 7) |
| BET | Stardust entry reconstruction, AIAA 2008-1198, [NTRS 20080008567](https://ntrs.nasa.gov/citations/20080008567) | Sequencer settings, 13.5 rpm spin, baroswitch ±730 m (p. 2); landing coordinates Fig. 3 (p. 3); drogue 31.03 km, main 3.428 km, timings (pp. 5–6); baroswitch temperature shifts (p. 6); peak 32.89 g |
| Reconstruction slides | [NTRS 20080013470](https://ntrs.nasa.gov/citations/20080013470) | Mass 45.8 kg, entry time (p. 2); radar track on the chutes, Fig. 9 (p. 13, third image, the paper's Fig. 9 at full size) |
| Aero paper | Mitcheltree et al., AIAA 97-2304, [NTRS 20040105538](https://ntrs.nasa.gov/citations/20040105538) | Geometry and nose radius (p. 2); Knudsen bridge Eqs. 1–2; C_A Figs. 3, 15; DSMC Table 1; normal force and moment Figs. 2, 7, 16–17, Tables 2, 3, 5 |
| Spin tunnel | [NTRS 19970017058](https://ntrs.nasa.gov/citations/19970017058) | Older inertia tensor, Table 1 (p. 4, sensitivity case); drogue drag area 2.24 ft² (p. 10), the old drogue, kept for comparison |
| Ref 5 | Desai, Mitcheltree, Cheatwood, AIAA 97-3812, [NTRS 19970026977](https://ntrs.nasa.gov/citations/19970026977) | Entry pointing and tip-off 3σ, Table 1 (spin study only); pitch/yaw damping spread ±0.15 3σ and ablation mass ±10% 3σ, Table 2; mass properties, Table 3; nominal attitude, Fig. 5 (the C_mq fit) |
| Press kit | [JPL Stardust return press kit](https://www.jpl.nasa.gov/news/press_kits/stardust-return.pdf) | 45.7 kg cross-check (p. 28). Its 8.2 m main (p. 29) isn't the nominal diameter, so it's no longer used |
| Cruz & Lingard | Aerodynamic decelerators for planetary exploration: past, present, and future, [NTRS 20060028185](https://ntrs.nasa.gov/citations/20060028185) | 0.83 m disk-gap-band drogue and 7.3 m triconical main, nominal diameters; main sized for 4.4 m/s (Table 3, p. 7; text, p. 13) |
| OSIRIS-REx EDL | Francis et al., [NTRS 20240000629](https://ntrs.nasa.gov/citations/20240000629) | Cross-check: its parachutes are build-to-print Stardust copies, 0.8 m DGB and 7.3 m triconic (p. 4) |
| Tianwen-1 parachutes | Space: Science & Technology 2022, [doi 10.34133/2022/9805457](https://doi.org/10.34133/2022/9805457) | Triconical C_D0 0.80–0.96, disk-gap-band 0.4 (Pathfinder type) to 0.6 (Viking type) (pp. 3–4). A handbook range quoted without its source; Knacke's manuals weren't reachable |
| CT scan | McNamara et al., X-ray computed tomography inspection of the Stardust heat shield, IPPW-7 | Recession 6–6.5 mm at the apex, about 3 mm at the edge, 58 mm nominal thickness |
| PICA | Covington, Performance of a light-weight ablative thermal protection material for the Stardust capsule, [NTRS 20070014634](https://ntrs.nasa.gov/citations/20070014634) | PICA density 0.266 g/cm³ from the flight heat shield's lot (p. 2) |
| USSA 1976 | U.S. Standard Atmosphere 1976, [NTRS 19770009539](https://ntrs.nasa.gov/citations/19770009539) | Atmosphere below 86 km (formulas) and above (Table I, pp. 68–69) |
| GRAM-80 | GRAM Mod 3, NASA CR-3256, [NTRS 19800011423](https://ntrs.nasa.gov/citations/19800011423) | Two-scale density: large-scale variance fraction (p. B-58), vertical and horizontal scales (p. D-36) |
| GRAM-95 | NASA TM-4715, [NTRS 19960001687](https://ntrs.nasa.gov/citations/19960001687) | The two-scale perturbation model, Sec. 2.6 |
| NRLMSIS 2.1 | via [pymsis](https://github.com/SWxTREC/pymsis) | Entry-day density, 2006-01-15 09:57:20 UTC, 41° N 118° W |
| WGS84 | NIMA TR8350.2 | Ellipsoid, J2, normal gravity (Table 3.4) |
| SLC sounding | University of Wyoming sounding archive, [station 72572, 12 UTC 2006-01-15](https://weather.uwyo.edu/wsgi/sounding?datetime=2006-01-15%2012:00:00&id=72572&type=TEXT:LIST&src=UNKNOWN) | Winds that actually blew, for the reconstruction cases only (`slc`, `reconstruct_slc`). Launched ~2 h after landing, ~130 km east of the landing |
| Ground | USGS 3DEP; NOAA GEOID18 | Surface 1291.3 m MSL and geoid −18.70 m at 40.3683° N 113.5224° W |
| Heating | Sutton & Graves, NASA TR R-376 | Stagnation heating proxy, and the time shape of the ablation |

## SPICE kernels (pinned by sha256 in `data/make_spk_track.py`)

| Kernel | sha256 |
|---|---|
| `naif0012.tls` | `678e32bdb5a744117a467cd9601cd6b373f0e9bc9bbde1371d5eee39600a039b` |
| `earth_620120_260806.bpc` | `652b02c0b3a5a283d393497f7f96e1fe4aa47ee6dcc035a089eb9e6b5df86643` |
| `sdu_s_src.bsp` | `5926b67297097e7a69f546d50703cdb89531b1615c87f5bb82f00291ca7812f4` |

Capsule object −29900, centered on Earth (399). Coverage ends 2006-01-15T10:03:54.81566 UTC; a lookup
one second later is refused.

## Data files

| File | Made by | From | Checked by |
|---|---|---|---|
| `spk_track.csv` | `make_spk_track.py` | SPK, every second, ITRF93, no wind; `t_s` from 09:56:42.300 UTC and `et_s` in TDB seconds past J2000 | Primer checkpoints within 0.36 m and 0.03 m/s, the last one at the exact coverage end (432.51566 s). The same script also checks the entry crossing (+0.00895 s, 12.799401 km/s, −8.212372°, 134.44261 km, Earth-fixed 12.450706 km/s) and the 3 g proxy (up 36.683 s, down 117.094 s, peak 31.44 g at 61.0 s; first-crossing drogue at 51.72 s, before the peak) |
| `entry_state_cirs.csv` | `make_entry_state.py` | Primer J2000 entry state → CIRS + Earth rotation angle (astropy/ERFA) | Reproduces the primer's latitude, longitude, height and speed to the meter (and Check 10) |
| `msis_2006-01-15.csv` | `make_msis_profile.py` | NRLMSIS 2.1 | Check 9 |
| `ussa1976_86_150km.csv` | typed by hand | USSA 1976 Table I | Check 9 |
| `balloon_winds_primer.csv` | typed by hand | Primer's 11-row table | — |
| `balloon_winds_ops_p6.csv` | `digitize_balloon.py` | Ops paper p. 6, wide balloon traces | Primer calibration vs gridlines ≤ 1.1 px; matches the primer table within 0.3 m/s |
| `gram_nominal_winds.csv` | `digitize_balloon.py` | Ops paper p. 6, GRAM nominal line | Against the envelope midpoint: east +0.84, north +0.17 m/s |
| `slc_winds_2006-01-15_12z.csv` | `make_slc_winds.py` | SLC sounding: 140 levels, 1289–32,166 m; "from" direction turned into toward east/north, geopotential into geometric height | Against the winds the radar track implies (by band, 19–1.4 km): drift error 1.1 km against the revised forecast's 5.4. Cross-checked with NARR reanalysis (not kept) |
| `gram_wind_sigma.csv` | `digitize_balloon.py` | Ops paper p. 6, dashed envelopes, σ = (upper − lower)/6 | Overlay |
| `gram_density_sigma.csv` | `digitize_balloon.py` | Ops paper p. 6, density plot | Own calibration, 0.6 px |
| `gram80_density_scales.csv` | `make_gram80_scales.py` | GRAM-80 pp. B-58, D-36, folded along `spk_track.csv` | Check 16 (band average 0.662 vs theory 0.669) |
| `fig15_ca_vs_mach.csv` | `digitize_fig15.py` | Aero paper Fig. 15 | `fig15_overlay.png` |
| `aero_tables.csv` | `digitize_aero.py` | Aero paper Tables 2, 3, 5, typed | Check 19c |
| `aero_free_molecular.csv` | `digitize_aero.py` | Aero paper Fig. 2 (deskewed 0.7°) | `aero_overlay.png`, Check 19c |
| `aero_moment_cg036.csv` | `digitize_aero.py` | Aero paper Fig. 7 (C_m about 0.36 D, four Knudsen numbers) | Middle curves match the sin² bridge within 0.0017 |
| `aero_alpha5_mach.csv` | `digitize_aero.py` | Aero paper Figs. 16–17 and Table 5 | `aero_overlay.png`, Check 19c |
| `bet_fig9_track.csv` | `digitize_fig9.py` | Reconstruction slides p. 13 (BET Fig. 9): 52 radar markers (34.8 → 6.0 km), then a curve through the overlapping markers below; `alt_msl_km`, east-negative `lon_deg` | Ticks within 1.18 px; curve and markers agree within 0.08 km where both exist; track ends 0.20 km from the BET Fig. 3 landing. `fig9_overlay.png`; Check 25; the editor's red line |
| `recovery_boundary.csv` | — | ASSUMPTION: 80 × 40 km along the 103.9° track, centered on the target | — |

The overlay PNGs draw the traced points over the original plots, so the digitizing can be checked
without downloading the PDFs.

## Derived, not measured

- **Drogue C_D0 0.50**: fitted on the forced run so the 31.03 → 3.428 km drop takes the flight's
  331.3 s (0.385 gave 318.9 s, 0.45 gave 327.1 s). Inside the 0.4–0.6 disk-gap-band range.
- **Ablation 0.646 kg, centered 0.112 m behind the nose**: the CT recession, linear in radius, times
  PICA density over the nose cap and 60° cone. Checked against a flat 5 mm burn by hand (Check 24a).
- **Heat load 2.1007e8 J/m²** (`vehicle.HEAT_LOAD_J_M2`): Sutton–Graves summed to the drogue on the
  nominal. It only sets the shape of the burn in time; the CT sets the total.
- **Baroswitch trip altitude at +10 °C**: 10.11 psi in the 1976 atmosphere, shifted by the BET
  temperature table. The −10 °C point is BET's inference from the flight.
- **Inertia products**: Ref 5 Table 3 read as CAD products and negated for Elodin.
- **Pitch damping C_mq −0.12**: swept over −0.15…+0.15 until the mean angle of attack matched Ref
  5's simulated nominal (Fig. 5 text: ~1.5° at Mach 12, ~2.5° at Mach 2, ~3° at the drogue).

## Assumptions

| Where | Value | Why |
|---|---|---|
| `vehicle.MIN_ARMED_S` | 10 s | Hold after arming so density bumps can't make the g-switch chatter (Check 17). Not a flight setting |
| `vehicle.FILL_S` | 1 s linear | PLACEHOLDER: no source measures parachute fill time |
| `vehicle.CD_DROGUE` | 0.50 | Fitted to the flight's drogue leg, not measured. Can't tell drogue drag from capsule drag |
| `vehicle.CD_MAIN` | 0.88 | Middle of the 0.80–0.96 triconical range; Stardust's own number (Witkowski, AIAA 99-1741) not found. Gives 4.4 m/s at sea level |
| `vehicle._ablation` | Recession linear in radius, at virgin density | The CT gives the apex and edge; pyrolysis in the char layer would add about 0.11 kg |
| `world.ablate` | Mass loss follows the heating integral | No time history of the recession exists; the inertia tensor stays fixed |
| `vehicle.CMQ` | −0.12 | No published nominal. Fitted to Ref 5's simulated attitude, not flight data (nothing on board measured it) |
| `vehicle` C_N, C_m | C_N ∝ sin α past 10°, continuum C_m shape held below Mach 12 | Data stops there |
| `vehicle.INERTIA_OFF_DIAG` | Table 3 products, negated | Sign convention not stated |
| `vehicle.CG_OFFSET_M` | Table 3 y/z taken as our axes | Axes not stated |
| `vehicle.DEBOUNCE_N` | 3 reads (15 ms) | Switch must read open this many times in a row. A design decision the primer asks to publish |
| `vehicle.BARO_TAU_S` | 0.1 s | Baroswitch port lag |
| `vehicle.GSW_OFFSET_M` | on the cg | Switch mounting position unknown |
| `vehicle` logger | 200/50/10 Hz, ±50 and ±16 g, bias 0.02 g, noise 0.01 g, 5 Pa, 0.2 °C | The primer's proposed rates; ranges and errors are generic |
| `forecast` pre-entry | available E−4.5 h | Papers only say it existed before the separation go |
| `dispersions.CORRELATION_LENGTH_M` | 5 km | Small-scale wind and density correlation (GRAM-80 small scale is similar) |
| `dispersions.SIGMA_CG_RADIAL_M` | ±0.254 mm (3σ) per axis | Table 2 gives one radial number |
| `dispersions.SIGMA_CMQ` | ±0.15 (3σ), Gaussian, unclipped | Ref 5 Table 2's spread, centered on our fitted −0.12 instead of Ref 5's unpublished nominal |
| `dispersions.SIGMA_ABLATION_FRAC` | ±10% (3σ), Gaussian | Ref 5 Table 2, scaled on our CT-based total |
| `dispersions.SIGMA_CA_FRAC` | ±3% (3σ) | Beyond ops Table 2 |
| `dispersions.SIGMA_BARO_M` | ±730 m (3σ) | BET p. 2, treated as Gaussian |
| `dispersions.WEAKENED_WIND_SCALE` | 0.5 | The "storm eased" truth case |
| `editor.py` day sun | 40° up, south-southeast | For visibility; the real entry was at night. `STARDUST_NIGHT=1` uses the real sun from the entry time instead |
| `world.GROUND_SPIN_DAMPING` | 3/s | How fast the spin stops on the ground; no source, matched to `GROUND_FRICTION`. Acts only after touchdown, so nothing scored changes |
| `editor.py` glow | full at 1200 W/cm², white from 2500 to 3500 K, ε = 0.9 | Display only. Temperature is radiative equilibrium on cold-wall heating, so it runs hot (~3860 K at peak against ~3000–3400 K for PICA); it only sets the color |
| `editor.py` `LIFT_M` | 2 m | Display only: the editor's terrain is ~1.5 m above our ground where the nominal lands |
| `atmosphere.WIND_TABLES["slc_12z"]` | SLC balloon stands in for Dugway's winds | Reconstruction only: no wind was measured on the capsule's path. The balloon is 130 km east and 2 h late; it's the nearest measurement, not the winds the capsule felt. Its east wind under the main (+10 m/s at 3.6–2.5 km) is about twice what the radar implies |
| `editor.py` `K_DRAG` | arrow length k·√\|F\|, k = 2/√(weight) | Display only: square root so 5 N to 15 kN fits on screen, weight draws 2 m so the drogue (1.2–1.6 m) clears the 0.8 m capsule. Arrow thicknesses (chutes 0.2, capsule 0.08, wind 0.04) keep the overlapping arrows apart. No source |
| `world.radar_point` | radar track matched by height | Display only: Fig. 9 has no times, so the red line shows where the radar saw the capsule at our height, linear between digitized points. 19 of the 129 points (on the curve below 2.7 km, where the traced height ticks back up by up to 57 m, under 1 px) are dropped so height only falls |
| `recovery_boundary.csv` | 80 × 40 km | A declared exercise boundary, not a real one |
| `check.RADAR_STEP_S` | 5 s | The radar's sample interval isn't published; the Fig. 9 marker gaps bunch at multiples of 5 s on our clock |
| `check.RADAR_STEP_TOL`, `RADAR_ALT_RMS_M` | 2%, 300 m rms | Check 25 limits, set from the digitizing (1 px ≈ 80 m), not a source |
| `check.SPK_HYPERSONIC_S`, `SPK_LAG_LIMIT_S` | 65 s, 0.25 s | Check 14's graded window and lag, picked after seeing the run; only the 2% speed limit leans on a source (BET's 0.83% drag) |
