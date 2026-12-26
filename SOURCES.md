# Sources

Every number the sim uses comes from one of the papers below, or is marked as an assumption at the
end. Pages are PDF pages of the NTRS downloads.

## Papers and data

| Short name | Document | Used for |
|---|---|---|
| Primer | [elodin#1096](https://github.com/elodin-sys/elodin/issues/1096) | Brief, entry state, checkpoints, 3 g proxy values, 11-row balloon table, 4.5 m/s preflight landing speed, acceptance tests |
| Ops paper | Entry, descent and landing operations analysis for the Stardust capsule, [NTRS 20060028186](https://ntrs.nasa.gov/citations/20060028186) | Requirements (p. 3), dispersion Table 2 (p. 5), balloon and GRAM winds and density spread (p. 6), footprint Table 3 (p. 8), forecasts Fig. 10 and text (p. 9) |
| Ops journal version | [NTRS 20090004445](https://ntrs.nasa.gov/citations/20090004445) | 6DOF through drogue, then 3DOF (p. 9); Table 2 separation and mass-property 3σ (p. 7) |
| BET | Stardust entry reconstruction, AIAA 2008-1198, [NTRS 20080008567](https://ntrs.nasa.gov/citations/20080008567) | Sequencer settings, 13.5 rpm spin, baroswitch ±730 m (p. 2); landing coordinates Fig. 3 (p. 3); drogue 31.03 km, main 3.428 km, timings (pp. 5–6); baroswitch temperature shifts (p. 6); peak 32.89 g |
| Reconstruction slides | [NTRS 20080013470](https://ntrs.nasa.gov/citations/20080013470) | Mass 45.8 kg, entry time (p. 2) |
| Aero paper | Mitcheltree et al., AIAA 97-2304, [NTRS 20040105538](https://ntrs.nasa.gov/citations/20040105538) | Geometry and nose radius (p. 2); Knudsen bridge Eqs. 1–2; C_A Figs. 3, 15; DSMC Table 1; normal force and moment Figs. 2, 7, 16–17, Tables 2, 3, 5 |
| Spin tunnel | [NTRS 19970017058](https://ntrs.nasa.gov/citations/19970017058) | Older inertia tensor, Table 1 (p. 4, sensitivity case); drogue drag area 2.24 ft² (p. 10) |
| Ref 5 | Desai, Mitcheltree, Cheatwood, AIAA 97-3812, [NTRS 19970026977](https://ntrs.nasa.gov/citations/19970026977) | Entry pointing and tip-off 3σ, Table 1 (spin study only); mass properties, Table 3 |
| Press kit | [JPL Stardust return press kit](https://www.jpl.nasa.gov/news/press_kits/stardust-return.pdf) | 8.2 m main (p. 29), 45.7 kg cross-check (p. 28) |
| USSA 1976 | U.S. Standard Atmosphere 1976, [NTRS 19770009539](https://ntrs.nasa.gov/citations/19770009539) | Atmosphere below 86 km (formulas) and above (Table I, pp. 68–69) |
| GRAM-80 | GRAM Mod 3, NASA CR-3256, [NTRS 19800011423](https://ntrs.nasa.gov/citations/19800011423) | Two-scale density: large-scale variance fraction (p. B-58), vertical and horizontal scales (p. D-36) |
| GRAM-95 | NASA TM-4715, [NTRS 19960001687](https://ntrs.nasa.gov/citations/19960001687) | The two-scale perturbation model, Sec. 2.6 |
| NRLMSIS 2.1 | via [pymsis](https://github.com/SWxTREC/pymsis) | Entry-day density, 2006-01-15 09:57:20 UTC, 41° N 118° W |
| WGS84 | NIMA TR8350.2 | Ellipsoid, J2, normal gravity (Table 3.4) |
| Ground | USGS 3DEP; NOAA GEOID18 | Surface 1291.3 m MSL and geoid −18.70 m at 40.3683° N 113.5224° W |
| Heating | Sutton & Graves, NASA TR R-376 | Stagnation heating proxy |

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
| `gram_wind_sigma.csv` | `digitize_balloon.py` | Ops paper p. 6, dashed envelopes, σ = (upper − lower)/6 | Overlay |
| `gram_density_sigma.csv` | `digitize_balloon.py` | Ops paper p. 6, density plot | Own calibration, 0.6 px |
| `gram80_density_scales.csv` | `make_gram80_scales.py` | GRAM-80 pp. B-58, D-36, folded along `spk_track.csv` | Check 16 (band average 0.662 vs theory 0.669) |
| `fig15_ca_vs_mach.csv` | `digitize_fig15.py` | Aero paper Fig. 15 | `fig15_overlay.png` |
| `aero_tables.csv` | `digitize_aero.py` | Aero paper Tables 2, 3, 5, typed | Check 19c |
| `aero_free_molecular.csv` | `digitize_aero.py` | Aero paper Fig. 2 (deskewed 0.7°) | `aero_overlay.png`, Check 19c |
| `aero_moment_cg036.csv` | `digitize_aero.py` | Aero paper Fig. 7 (C_m about 0.36 D, four Knudsen numbers) | Middle curves match the sin² bridge within 0.0017 |
| `aero_alpha5_mach.csv` | `digitize_aero.py` | Aero paper Figs. 16–17 and Table 5 | `aero_overlay.png`, Check 19c |
| `recovery_boundary.csv` | — | ASSUMPTION: 80 × 40 km along the 103.9° track, centered on the target | — |

The overlay PNGs draw the traced points over the original plots, so the digitizing can be checked
without downloading the PDFs.

## Derived, not measured

- **Main parachute C_D 0.68**: backed out of the 4.5 m/s preflight landing speed.
- **Baroswitch trip altitude at +10 °C**: 10.11 psi in the 1976 atmosphere, shifted by the BET
  temperature table. The −10 °C point is BET's inference from the flight.
- **Inertia products**: Ref 5 Table 3 read as CAD products and negated for Elodin.

## Assumptions

| Where | Value | Why |
|---|---|---|
| `vehicle.MIN_ARMED_S` | 10 s | Hold after arming so density bumps can't make the g-switch chatter (Check 17). Not a flight setting |
| `vehicle.FILL_S` | 1 s linear | PLACEHOLDER: no source measures parachute fill time |
| `vehicle.CMQ` | 0 | No published pitch damping (Ref 5 only gives ±0.15). The conservative choice for attitude |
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
| `dispersions.SIGMA_CA_FRAC` | ±3% (3σ) | Beyond ops Table 2 |
| `dispersions.SIGMA_BARO_M` | ±730 m (3σ) | BET p. 2, treated as Gaussian |
| `dispersions.WEAKENED_WIND_SCALE` | 0.5 | The "storm eased" truth case |
| `recovery_boundary.csv` | 80 × 40 km | A declared exercise boundary, not a real one |
