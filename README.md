# Stardust sample return

An Elodin simulation of Stardust's sample return capsule on January 15, 2006: a spinning,
unsteered capsule entering over Utah at 12.8 km/s, its parachute sequencer, and the landing
forecast the recovery team searched with. The brief and acceptance tests are the primer in
[elodin#1096](https://github.com/elodin-sys/elodin/issues/1096).

Two things happened on the day. The main parachute opened 19.3 s before its timer would have
fired it, and a balloon launched hours before entry moved the predicted landing about 11 km north
after the capsule had already been released. The sim reproduces both and explains why neither was a
fault.

## Quick start

```bash
uv sync                                          # Python 3.13 + Elodin into .venv
uv run python -m stardust_sim.check              # 23 self-checks
uv run python -m stardust_sim.run                # nominal flight on the balloon winds
uv run python -m stardust_sim.run reconstruct    # the sequencer's timing vs the real chute times
elodin editor editor.py --addr '[::]:2250'       # watch it in the Elodin editor (STARDUST_CASE=pre_entry ...)
```

```
revised
  peak_g 33.46
  drogue_t 131.14
  drogue_mach 1.42
  main_t 464.54
  main_cause baro
  touch_t 811.61
  touch_mps 4.78
  touch_sink_mps 4.78
  touch_drift_mps 9.53
  touch_drift_deg 133.17
  ...
  miss_km 8.26
  vs_real_km 4.74
  requirements pass
  99% ellipse 31.1 x 4.3 km, real landing OUTSIDE
  touch_t sd 41.3 s over 1000 runs
```

At touchdown the capsule sinks at 4.78 m/s and drifts 9.5 m/s with the surface wind (ground
relative). Scoring ends at the first crossing of the ground, interpolated between ticks. The spread
comes from the campaign.

Cases for `run`: `revised` (balloon winds, default), `pre_entry` (GRAM nominal winds, the forecast
before the balloon), `weakened` (balloon winds at half strength), `reconstruct`.

## How it works

```
stardust_sim/world.py        Elodin world (200 Hz, RK4 6DOF): J2 gravity, WGS84, Earth rotation,
                             winds, capsule aero with full attitude until the drogue, then drag
                             along the relative wind; the two switches, a logger, the sequencer
stardust_sim/sensors.py      what the switches and the logger feel
stardust_sim/vehicle.py      every number of the capsule, with its source (see SOURCES.md)
stardust_sim/atmosphere.py   US Standard Atmosphere 1976, entry-day NRLMSIS density, wind tables
stardust_sim/dispersions.py  Monte Carlo inputs: seed -> settings (ops paper Table 2 and Ref 5)
stardust_sim/mc_sim.py       one campaign run, launched by `elodin monte-carlo run`
stardust_sim/ellipse.py      99% landing ellipses and sensitivities from a campaign
stardust_sim/recovery.py     search areas vs a declared recovery boundary: the weather story
stardust_sim/forecast.py     forecasts tagged by when they existed (release at E-4 h, balloon E-2 h)
stardust_sim/attitude.py     attitude grading and the spin-rate study
stardust_sim/scenario.py     what-if runs (wind, baroswitch temperature, drogue drag)
stardust_sim/check.py        self-checks 1-23
editor.py                    opens a case in the Elodin editor: 3D capsule with nose and velocity
                             arrows; height, speed, decel, pressure, switch, timer and chute graphs
assets/capsule.glb           the capsule shape for the editor (data/make_capsule_glb.py, aero paper p. 2)
data/                        tables digitized from the papers, and the scripts that made them
mc/                          campaign plans, the score hook and (git-ignored) results
```

The sequencer is the flight logic from the reconstruction paper (BET). Like Stardust, it reads two
switches, not numbers: a g-switch that closes above 3 g along the capsule's axis, and a baroswitch
that closes above 10.11 psi at its port. It reads them every 5 ms tick.

1. **Arm** when the g-switch closes.
2. **Start the drogue timer** when it opens again, which is after the peak. A detector that
   fires on the first crossing would deploy the drogue at +51.7 s, before peak heating
   (`make_spk_track.py` shows this on NASA's own trajectory). The switch must read open 3 times
   in a row (15 ms), and the arm is held for 10 s so density bumps can't make it chatter (both
   ASSUMPTION, Checks 17 and 23).
3. **Drogue** 15.04 s later.
4. **Main** when the 350.6 s timer runs out **or** the baroswitch sees 10.11 psi, whichever comes
   first. If both trip on the same tick, the sequencer keeps both reasons and issues one request
   (Check 21). The locator beacon latches on here.

Every step of this is an Elodin component you can graph: the switch states, the open count, the
timers left, the requests sent, the drag area through each fill ramp (`cda_m2`), the locator, and
`weather_version`, which records the winds the run flew (0 none, 1 GRAM, 2 balloon, 3 weakened).

## Why the main opened early

The timer is a clock; the baroswitch is an altimeter. The capsule reached the baroswitch's altitude
before the clock ran out, so the pressure path fired first. Cold electronics (about −10 °C,
inferred) made it trip about 330 m higher than its +10 °C setting. Nothing failed: the sequencer is
built to take whichever trigger comes first, and the timer is there in case the pressure path
doesn't work. Check 21 flies both: with pressure valid the baro wins, and with pressure held
invalid the timer fires the main exactly 350.6 s after the drogue.

In the sim the baro wins by 17.2 s at +10 °C. On the real flight it won by 19.3 s.

## Why a better forecast can't change where the capsule lands

After release the capsule has no steering and no radio uplink. The balloon profile arrived on the
ground hours later and changed the **forecast**, which is where the team searched. It could not
change the capsule's path. In the code the capsule's world never reads the forecast.

## Results

### Forecasts vs the operations team

Each forecast is 1000 Monte Carlo runs (`mc/out/*_table2`). Positions are km east and north of the
target, and the ops values were measured off the ops paper's Fig. 10.

| | Center E, N km | Miss | 99% ellipse | Area |
|---|---|---|---|---|
| Pre-entry, ops | −4.94, −1.78 | 5.25 km | 45.1 × 19.2 km | 680 km² |
| Pre-entry, ours | −4.75, −2.22 | 5.25 km | 36.8 × 18.5 km | 536 km² |
| Revised, ops | −2.02, +8.99 | 9.22 km | 38.1 × 8.2 km | 245 km² |
| Revised, ours | −1.57, +7.94 | 8.10 km | 31.2 × 4.3 km | 105 km² |

Requirements, graded on every run: peak deceleration below 40 g, drogue Mach between 1.2 and 1.6,
attitude below 10° at entry and peak heating, below 30° at the drogue. 997 of 1000 pre-entry runs
pass (99.1–99.9%) and 995 revised (98.8–99.8%). All failures are drogue Mach just above 1.6, and
every run lands. The worst attitude at the drogue is 24.8° (25.7° in the storm truth), under the
30° limit.

### The weather story

`uv run python -m stardust_sim.recovery` scores both forecasts' 99% search areas against two
"truths" flown as their own campaigns: the storm as the balloon measured it, and the storm at half
strength.

| Search area | Holds storm truth | Holds weakened truth |
|---|---|---|
| Pre-entry (536 km²) | 0.9% | 98.5% |
| Revised (105 km²) | 98.7% | 0.0% |

If the storm held, the balloon cut the search by a factor of 9.5 at equal confidence. The real
landing sits between the two clouds, just outside the revised ellipse. The ops paper puts this down
to the winds easing after the balloon flew.

### Reconstruction: sequencer timing vs model error

`run reconstruct` flies the revised weather twice: once with the sequencer deciding, and once with
the chutes forced open at the times seen on video.

| | Blind | Forced | Real |
|---|---|---|---|
| Drogue | 131.14 s, 32.44 km, Mach 1.42 | 137.9 s, 30.85 km, Mach 1.20 | 137.9 s, 31.03 km, Mach 1.23 |
| Main | 464.54 s, 3.04 km MSL | 469.2 s, 2.84 km MSL | 469.2 s, 3.43 km MSL |
| Distance from real landing | 4.74 km | 4.34 km | 0 |

Fixing the timing only moves the landing 0.4 km closer, so most of the miss is weather, not the
sequencer. The forced run also exposes two model errors that the blind run hides: at the real drogue
time our capsule is 180 m low and slightly slow, and under the drogue it falls about 8% too fast
(590 m low by the main).

Nobody measured the g-switch edge. The run prints three estimates:

| | Switch opens | Drogue |
|---|---|---|
| NASA trajectory (3 g proxy) | 117.09 s | 132.13 s |
| Our sim | 116.09 s | command 131.14 s, full 132.14 s |
| Video minus the 15.04 s timer | 122.86 s, only if there were no delays | 137.9 s |

If the switch opened on the proxy's edge, mortar, inflation and visibility delays add up to 5.8 s.
The proxy comes from a trajectory, not an accelerometer, so this bounds the delay; it doesn't
measure it.

## Monte Carlo

```bash
uv run ~/.cargo/bin/elodin monte-carlo run stardust_sim/mc_sim.py \
    --campaign mc/campaign.toml --plan mc/revised_table2/plan.csv --out mc/out/revised_table2
uv run python -m stardust_sim.ellipse       # 99% ellipses, printed
uv run python -m stardust_sim.recovery      # -> out/forecast/
```

About 42 minutes per 1000 runs. Each plan folder has a README with its own command. The four
campaigns behind the tables are `pre_entry_table2`, `revised_table2`, `truth_storm_table2` and
`truth_weakened_table2`. The older folders are the same runs (paired by seed) with less dispersed:
`_att` used Ref 5's wider separation errors and fixed mass properties, and `_2scale` had no
attitude errors at all. Against `_att`, the mass properties move each landing about 90 m (median)
and the ellipses by under 0.1 km. The campaign uses database port 3240, so an editor left open on 2240
doesn't block it.

What's dispersed:
- entry angle;
- density (two-scale, GRAM-80 scales) and, before the balloon, winds;
- drogue and main drag area, g-switch level and timers (all uniform, ops Table 2);
- baroswitch altitude;
- capsule axial force;
- separation pointing (±0.56°), tip-off rates (±2.83°/s, uniform) and roll rate (±12°/s);
- cg (±0.254 mm radial and axial), inertias (±2/5/5%) and cross products (±0.003 kg m²).

The last two lines follow ops Table 2 (3σ). That's every row except the entry covariance (Ref 6,
not published) and ablation (no nominal mass loss found).

## Known gaps

- **Downrange ellipses are short** by 7–8 km against ops. GRAM-95's large-scale density fraction
  isn't published; we use GRAM-80's.
- **Revised crossrange is 4.3 km against 8.2.** Not the entry state (ops Table 3), and not the
  capsule's attitude: dispersing it moved the ellipse by under 0.1 km.
- **Early drag runs 3–7% high** between 55 and 31 km (NRLMSIS vs GRAM-95). This puts the drogue at
  131 s against 137.9 s.
- **Under the drogue the capsule falls about 8% fast** (Check 12, reconstruction).
- **Attitude at the drogue is 12.6°** against about 3° in Ref 5, because there's no pitch damping
  (no published value; ASSUMPTION).
- **Mass isn't dispersed** (not a Table 2 row).

## Switches and logger

The switches drive the flight. A separate logger records what instruments would have shown: a
±50 g and a ±16 g accelerometer at 200 Hz, pressure at 50 Hz and temperature at 10 Hz, with bias
and noise. Stardust had no such recorder, so these channels are flagged `simulated` and nothing in
the flight reads them. Check 23 tests both and their faults:

- The axial reading and the total deceleration cross 3 g on the same tick: on a blunt capsule the
  air force points almost straight along the axis.
- The ±16 g channel clips for 32 s through the peak, so it can't grade the 40 g requirement.
- The deceleration ripples by about 0.1 g with the capsule's wobble near the 3 g edge, so 0.1 g of
  switch flicker moves the drogue up to about 2 s early. Debounce only helps a little.
- **A stuck g-switch loses both chutes**: the main waits for the drogue, which waits for the
  g-switch. So does a reset in the 15 s between the falling edge and the drogue. We don't know
  whether Stardust had redundant switches or memory that survived a reset; the sim has neither.

The `_table2` campaigns fly the switches. (Older folders don't, but that moves landings by meters.)

## Not modeled

- **Parachute filling** beyond a 1 s linear ramp (PLACEHOLDER: no source measures it), opening
  loads, and attitude under canopy.
- **Ablation and mass loss.**
- **Ground contact.** The capsule rests on a ground spring after touchdown. It's only a floor;
  scoring ends at the first crossing of the surface.
- **SITL/HITL, a flight board trace and the infrared light-curve masks.**
- **Switch hardware details**: redundancy, switch hysteresis, where the switches are mounted.

## Data

The CSVs in `data/` are committed. Each one comes from a script in the same folder that downloads its
source, checks its calibration, and prints `ok`/`FAIL` (see SOURCES.md). You only need the scripts to
reproduce or audit the tables:

```bash
uv run --with spiceypy python data/make_spk_track.py           # NASA kernel: track, entry, 3 g proxy
uv run --with astropy --with pyerfa python data/make_entry_state.py
uv run --with pymsis python data/make_msis_profile.py
uv run --with pypdf --with pillow python data/digitize_balloon.py
uv run --with pypdf --with pillow python data/digitize_aero.py
uv run --with pypdf --with pillow python data/digitize_fig15.py
uv run python data/make_gram80_scales.py
```
