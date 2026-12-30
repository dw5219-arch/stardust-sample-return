# Stardust sample return

An Elodin simulation of Stardust's sample return capsule on January 15, 2006: a spinning,
unsteered capsule entering over Utah at 12.8 km/s, its parachute sequencer, and the landing
forecast the recovery team searched with. The brief and acceptance tests are the primer in
[elodin#1096](https://github.com/elodin-sys/elodin/issues/1096).

Two things happened on the day. The main parachute opened 19.3 s before its timer would have
fired it, and a balloon launched hours before entry moved the predicted landing about 11 km north
after the capsule had already been released. The sim reproduces both (the early main once it flies the
real drogue time and the cold switch) and explains why neither was a fault.

[![The day view in the Elodin editor: entry, chutes and landing over Utah](https://img.youtube.com/vi/ufHufJyrZQ0/hqdefault.jpg)](https://youtu.be/ufHufJyrZQ0)
[![The reconstruction in the Elodin editor: measured winds and real chute times, against the radar track](https://img.youtube.com/vi/sRo_jCeALgM/hqdefault.jpg)](https://youtu.be/sRo_jCeALgM)

First video: the forecast as flown by the sim (the default `revised` case). Second: the reconstruction
(`reconstruct_slc`), which lands 1.8 km from the real landing instead of 4.4. Both are simulations,
not replays; the red line is the real radar track.

## Quick start

```bash
uv sync                                          # Python 3.13 + Elodin into .venv
uv run python -m stardust_sim.check              # 25 self-checks
uv run python -m stardust_sim.run                # nominal flight on the balloon winds
uv run python -m stardust_sim.run reconstruct    # the sequencer's timing vs the real chute times
uv run python -m stardust_sim.run reconstruct_slc  # the real flight rebuilt: measured winds, real chute times
elodin editor editor.py --addr '[::]:2250'       # watch it in the Elodin editor (STARDUST_CASE=pre_entry, STARDUST_NIGHT=1)
```

```
revised
  peak_g 33.59
  drogue_t 130.99
  drogue_mach 1.41
  main_t 481.59
  main_cause timer
  touch_t 840.15
  touch_mps 4.67
  touch_sink_mps 4.67
  touch_drift_mps 9.53
  touch_drift_deg 133.17
  ...
  miss_km 9.39
  vs_real_km 4.39
  requirements pass
  99% ellipse 31.1 x 3.6 km, real landing OUTSIDE
  touch_t sd 33.6 s over 10000 runs
```

At touchdown the capsule sinks at 4.67 m/s and drifts 9.5 m/s with the surface wind (ground
relative). Scoring ends at the first crossing of the ground, interpolated between ticks. The spread
comes from the campaign.

Cases for `run`: `revised` (balloon winds, default), `pre_entry` (GRAM nominal winds, the forecast
before the balloon), `weakened` (balloon winds at half strength), `reconstruct`, and two
reconstructions on winds measured after landing (see [Reconstruction with measured winds](#reconstruction-with-measured-winds)):
`slc` (sequencer deciding) and `reconstruct_slc` (real chute times). The editor takes the same names,
`STARDUST_CASE=reconstruct_slc`. Everything else, the video included, is the default `revised` case:
a simulation of the forecast, not a replay.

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
stardust_sim/check.py        self-checks 1-25
editor.py                    opens a case in the Elodin editor over Earth and Utah terrain (see below)
assets/capsule.glb           the capsule shape for the editor (data/make_capsule_glb.py, aero paper p. 2)
assets/overlays/forecast.json  ellipses, labels and recovery box for the editor (data/make_forecast_overlay.py)
assets/effects/stardust/     entry glow particle effects for the editor (shock layer, hot core, wake)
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
`weather_version`, which records the winds the run flew (0 none, 1 GRAM, 2 balloon, 3 weakened,
4 SLC after landing).

## The editor

`elodin editor editor.py --addr '[::]:2250'` opens the case over streamed Earth and Utah terrain
(Cesium World Terrain, Bing imagery), so it needs the network and the first frames can be coarse.

- **Capsule view**: a camera 5 m to the side of the capsule and 4 m above it. Yellow is the nose and
  cyan the relative wind (the air going past), both a fixed 1.2 m. The wind arrow is drawn thin
  because the drag arrows lie along it.
- **Drag arrows**: orange is the capsule's own aero force (mostly drag, plus a little lift at a few
  degrees of angle of attack), magenta the drogue, green the main. Each is zero until its chute
  opens, and the editor doesn't draw a zero arrow, so the drogue arrow appears at deployment and
  hands over to the main. The forces run from 5 N to 15 kN, so the length goes as the square
  root: L = k·|F|/√(|F| + 1) ≈ k√|F| (the +1 keeps a zero force from dividing by zero), with
  k = 2/√(weight), so the weight draws 2 m. Revised case:

  | When | Arrow | Force | Length |
  |---|---|---|---|
  | Peak entry, 62 s | orange | 14.9 kN | 11.5 m (off screen for a few seconds) |
  | Drogue opens, 131 s | magenta | 287 N, then 169 N | 1.6 m, then 1.2 m |
  | Under the drogue | orange | 285 N | 1.6 m |
  | Main opens, 482 s | green | 2.9 kN, then 437 N (the weight) | 5.1 m, then 2.0 m |
  | Under the main | orange | 5 N | 0.2 m |

  After the drogue the sim flies 3-DOF, so every drag force points straight along the relative
  wind and the arrows overlap. Under the drogue the capsule's own drag is bigger than the drogue's,
  so the chute arrows are drawn fat (0.2) and the capsule's thin (0.08): a magenta sleeve with an
  orange tip past it. The white trail runs through them too, since drag points back along the path.
- **Lines**: white is the sim's trajectory, with the part not yet flown drawn faint once the run
  has finished, so scrubbing back shows the path ahead. Red is the real flight: the range radar's
  track (BET Fig. 9, Check 25), drawn at the capsule's current height, so it starts once the
  capsule falls below 34.8 km and grows beside the white line. The gap between them is the
  revised forecast's wind error: about 1.2 km by 300 s and 4.4 km near the ground, the real
  landing outside the revised ellipse. The track has no times, so it's matched by height, not
  clock.
- **Icon**: a yellow marker on the capsule, shown only from more than 200 m away, so the capsule can
  be found from the forecast view; up close you see the mesh.
- **Entry glow**: GPU particles off the heat shield (`assets/effects/stardust/`, Bevy Hanabi files in
  the format pyrotechnique writes). An orange shock layer around the shield and a 2-3 m wake trailing
  behind it, plus an orange light that lights the backshell, scale with the nose heating (full at
  1200 W/cm^2, just above the 1130 peak). A white-hot core fades in on top as the shield passes
  2500 K and is full at 3500 K. The shield temperature is radiative equilibrium,
  T = (q / (0.9 sigma))^(1/4) = 665.33 q^(1/4) with q in W/cm^2, about 3860 K at the peak. That's
  hotter than the ~3000-3400 K quoted for PICA because q is cold-wall heating, so it only picks the
  color. It's a picture of the sim's heating, not a flow simulation. Look at it in the night view.
- **Ground forecast view**: straight down from 60 km over the target, with the pre-entry (tan) and
  revised (blue) 99% ellipses, the recovery box (cyan), the target and the real landing.
- **Graphs**: height, ground speed, deceleration, pressure, angle of attack (zero after the
  drogue, where attitude isn't flown), spin rate, nose heating, drag (capsule, drogue, main in the
  arrows' colors, 0-1 kN so the drogue's 0.17-0.29 kN is readable; the entry peak and the main's
  opening run off the top),
  phase and switches, timers.

The sim runs in an inertial frame, but terrain needs an Earth-fixed one. A display-only system,
`world.display`, writes Earth-fixed copies of the pose, the relative wind and the three drag forces
(in N), the radar point at the capsule's height, plus angle of attack, spin and heating. Nothing in
the flight reads them back (88 checks unchanged).

- The sun is pinned in daylight by default (ASSUMPTION), so the capsule and the ground are easy to
  see. The real entry was at 2:56 a.m. local. `STARDUST_NIGHT=1` shows the real sky instead: the
  editor places the sun from the clock (the run starts at the entry state's 09:56:42 UTC), which
  puts it 56° below the horizon, with stars and city lights. The capsule and the forecast map
  are dark in it, which is what the recovery team had. Night suits the first two minutes (the
  glow); day suits the chutes and the landing.
- The capsule, its arrows, emitters and white trail are drawn 2 m up (the red radar line isn't,
  it's off by kilometers anyway). The editor's terrain sits about
  1.5 m above our flat ground (1272.6 m) where the nominal lands, so drawn at its true height the
  capsule ends up buried. Across the ellipses the gap runs from about −3 to +6 m, so other landings
  float or sink a little. The height graph reads the sim, not the drawing.
- The emitters' positions come out mirrored in x in the editor (the nose is at −x), but their
  directions don't, so `editor.py` puts them at x = −0.283 m pointing −x. Found by looking, not
  documented; Falcon 9 and Apollo use `orientation="absolute"` and may not see it.
- The overlay sits 300 m up (the box 300 m above the terrain under it), because coarse terrain
  tiles otherwise cover it. From 60 km that shifts it by a pixel or two.
- Rerun `uv run python -m data.make_forecast_overlay` after new campaigns. It draws the 10k
  forecasts.
- Assets go into the database when it's created. If a sim from an earlier session still holds
  2250, the editor reconnects to it with the old layout, overlay and effects, even after you close
  the window: kill it first (`kill $(lsof -t -iTCP:2250 -sTCP:LISTEN)`). Start the editor from the
  repo folder, or it can't find `editor.py` or the assets.

## Why the main opened early

The timer is a clock; the baroswitch is an altimeter. The capsule reached the baroswitch's altitude
before the clock ran out, so the pressure path fired first. Cold electronics (about −10 °C,
inferred) made it trip about 330 m higher than its +10 °C setting. Nothing failed: the sequencer is
built to take whichever trigger comes first, and the timer is there in case the pressure path
doesn't work. Check 21 flies both: with a long timer the baro wins, and with pressure held
invalid the timer fires the main exactly 350.6 s after the drogue.

How much the baro wins by depends on when the drogue opened and how cold the switch was. Seconds the
baroswitch fires before the timer (negative: the timer wins):

| Drogue | +10 °C | −10 °C |
|---|---|---|
| Ours, 130.99 s | −0.5 s | +8.3 s |
| Real, 137.9 s | +7.2 s | +15.9 s |
| Flight | | +19.3 s |

The nominal flies +10 °C, and there the timer fires the main half a second before the baroswitch
would have. Our drogue opens 7 s early and 1.5 km high (early drag, see Known gaps), so the capsule
has farther to fall to 10.11 psi. With the real drogue time and BET's −10 °C the baro wins by 15.9 s,
3.4 s short of the flight. Before the drogue drag was fixed the baro won by 17.1 s, but only because
the capsule fell 4% too fast under the drogue.

## Why a better forecast can't change where the capsule lands

After release the capsule has no steering and no radio uplink. The balloon profile arrived on the
ground hours later and changed the **forecast**, which is where the team searched. It could not
change the capsule's path. In the code the capsule's world never reads the forecast.

## Results

### Forecasts vs the operations team

Each forecast is 10,000 Monte Carlo runs (`mc/out/pre_entry_10k`, `mc/out/revised_10k`), flown on
the same seeds so each run can be compared with itself. Positions are km east and north of the
target, and the ops values were measured off the ops paper's Fig. 10. Our centers come with 95%
intervals.

| | Center E, N km | Miss | 99% ellipse | Area |
|---|---|---|---|---|
| Pre-entry, ops | −4.94, −1.78 | 5.25 km | 45.1 × 19.2 km | 680 km² |
| Pre-entry, ours | −5.83 ± 0.12, −2.23 ± 0.07 | 6.24 km | 37.1 × 19.6 km | 570 km² |
| Revised, ops | −2.02, +8.99 | 9.22 km | 38.1 × 8.2 km | 245 km² |
| Revised, ours | −2.79 ± 0.10, +9.13 ± 0.03 | 9.54 km | 31.1 × 3.6 km | 87 km² |

99.0% of runs land inside each 99% ellipse (98.7–99.2%), so the fit holds. The real landing is
inside the pre-entry ellipse and outside the revised one.

Because the runs are paired, the balloon's effect can be read off run by run. It moved the mean
landing 11.76 km toward 15° (+3.04 ± 0.07 E, +11.36 ± 0.06 N). A single run moves 12.2 km (median),
and 95% of runs move 6.1–18.6 km. It cut the 99% area by 84.7% (84.3–85.0%); ops cut 64%.

Requirements, graded on every run: peak deceleration below 40 g, drogue Mach between 1.2 and 1.6,
attitude below 10° at entry and peak heating, below 30° at the drogue. 9981 of 10,000 runs pass in
each forecast (99.7–99.9%), and every run lands. 18 failures are drogue Mach just above 1.6 (worst
1.654), all from a g-switch level drawn high: a higher level is crossed sooner on the falling side of
the pulse, so the timer starts early and the drogue opens higher and faster. The g-switch draw
correlates 0.78 with drogue Mach; nothing else gets past 0.04. The 19th run reaches 31.6° at the
drogue because it drew C_mq at +3.7σ (+0.065, undamped), outside Ref 5's ±0.15 band. Its flight
database is kept in `mc/out/pre_entry_10k/runs/run_0003230/db`. With damping in, the attitude at the
drogue is 5.8° median and 13.5° at the 99th percentile (the old undamped campaigns' worst was 24.8°).

### The weather story

`uv run python -m stardust_sim.recovery` scores both forecasts' 99% search areas against two
"truths" flown as their own campaigns: the storm as the balloon measured it, and the storm at half
strength, 2000 runs each (`mc/out/truth_storm_2k`, `mc/out/truth_weakened_2k`). Intervals are 95%,
from 1000 bootstrap resamples of both the forecast and the truth.

| Search area | Holds storm truth | Holds weakened truth |
|---|---|---|
| Pre-entry (570 km²) | 0.1% (0.0–0.3%) | 98.1% (97.4–98.6%) |
| Revised (87 km²) | 99.2% (98.8–99.5%) | 0.0% (0.0–0.2%) |

Area each forecast needs to hold 99% of the truth:

| Truth | Pre-entry | Revised | Pre-entry / revised |
|---|---|---|---|
| Storm | 1149 km² (1103–1186) | 78 km² (75–95) | ×14.7 (12.2–15.1) |
| Weakened | 611 km² (579–647) | 959 km² (937–985) | ×0.64 (0.60–0.68) |
| Real landing | 358 km² | 468 km² | ×0.77 |

If the storm held, the balloon cut the search by a factor of about 15 at equal confidence. If it
weakened, the balloon made the search about 1.6 times bigger. The real landing sits between the two
clouds, just outside the revised ellipse, which is the weakened case. The ops paper puts this down
to the winds easing after the balloon flew. The ratio intervals resample the same runs from both
forecasts, which only works because they share seeds.

### Reconstruction: sequencer timing vs model error

`run reconstruct` flies the revised weather twice: once with the sequencer deciding, and once with
the chutes forced open at the times seen on video.

| | Blind | Forced | Real |
|---|---|---|---|
| Drogue | 130.99 s, 32.56 km, Mach 1.41 | 137.9 s, 30.94 km, Mach 1.18 | 137.9 s, 31.03 km, Mach 1.23 |
| Main | 481.59 s (timer), 3.06 km MSL | 469.2 s, 3.50 km MSL | 469.2 s, 3.43 km MSL |
| Distance from real landing | 4.39 km | 5.93 km | 0 |

Flying the real chute times moves the landing 1.5 km further away, not closer. The main opens 440 m
higher, so the capsule spends about 90 s longer under it in the storm winds. So the miss is weather,
not the sequencer. At the real drogue time our capsule is 90 m low and slightly slow; by the real main
time it is 70 m high.

Nobody measured the g-switch edge. The run prints three estimates:

| | Switch opens | Drogue |
|---|---|---|
| NASA trajectory (3 g proxy) | 117.09 s | 132.13 s |
| Our sim | 115.95 s | command 130.99 s, full 131.99 s |
| Video minus the 15.04 s timer | 122.86 s, only if there were no delays | 137.9 s |

If the switch opened on the proxy's edge, mortar, inflation and visibility delays add up to 5.8 s.
The proxy comes from a trajectory, not an accelerometer, so this bounds the delay; it doesn't
measure it.

### The descent, point by point

Event times only test a few moments. Two checks compare the whole descent against tracks of the
real capsule.

**Entry, against the SPK (Check 14).** NASA's pre-flight trajectory has a point every second down
to 4.3 km. The BET found the flown entry "indistinguishable" from it (drag within 0.83%), so for entry
it stands in for the reconstruction. For each SPK point the check finds when our no-wind run reaches
the same height, and how fast it's going there. Comparing at the same height keeps a small timing
slip from reading as a big height error: at 2 km/s of fall, 0.1 s is 200 m.

| SPK time | Height | Our lag | Our speed |
|---|---|---|---|
| 40 s | 73.5 km | 0.00 s | +0.2% |
| 60 s | 54.6 km | −0.20 s | +1.8% |
| 80 s | 45.2 km | +0.16 s | −5.3% |
| 100 s | 39.6 km | +0.98 s | −9.3% |
| 120 s | 34.8 km | +1.50 s | −11.2% |
| 130 s | 32.4 km | +1.64 s | −9.4% |

Through peak heating (0–65 s, down to about Mach 20) we stay within 0.23 s and 1.9%. Below that we
lose speed too fast: drag per unit mass, the drag deceleration over v², runs 6–12% above the SPK's
from Mach 20 to Mach 2.5. That number is density × C_A·A / m, so it can't tell our NRLMSIS density
from our Fig. 15 C_A (see Known gaps). The check grades 0–65 s and prints the rest. Under the
drogue we're 4% slower than the SPK, but Check 12 holds that leg to the flight, so there it's the
pre-flight drogue that was fast.

**Chutes, against the radar (Check 25).** The BET's Fig. 9 plots the range radar's 3D track from
34.8 km to the ground. `data/digitize_fig9.py` reads 52 separate markers down to 6 km, then a curve
through the overlapping ones below. The calibration fits every tick within 1.2 px, and the track ends
0.20 km from the real landing, which nothing was fitted to.

The paper doesn't say how often the radar sampled, but on our clock the gaps between markers bunch
at multiples of 5 s (a few are 10 s or 25 s: missed points). Counting the 5 s steps in each gap and
fitting time against step number, the forced run takes 5.07 s per radar step: 1.4% slow, the same
side as Check 12's 0.8%, and steady from 35 km to 6 km while the air thickens 20 times. Fixing the
step at 5 s and fitting only the radar's start time (123.4 s on our clock, 14 s before the drogue),
our height at each radar time is off by 208 m rms, worst 533 m at the top. One pixel of marker height
is about 80 m.

Drift, radar against the forced run (km):

| Leg | Radar east, north | Ours east, north |
|---|---|---|
| 34.8 → 6.0 km | 13.61, 0.42 | 14.01, 2.90 |
| 6.0 → 1.4 km | 2.39, 2.10 | 5.23, 4.16 |

East matches above 6 km. North doesn't below about 14 km, and below 6 km we drift twice as far:
the revised forecast winds are stronger down low than what blew. That is most of the forced run's
5.9 km miss. Check 25 prints the drift without grading it, since it's the forecast, not the physics.

### Reconstruction with measured winds

The default run flies the forecast, so in the editor its trail (white) ends 4.4 km from the radar
track (red). Comparing the two at the same height shows where the gap opens (sequencer deciding):

| Height | Sim east of radar | Sim north of radar | Gap |
|---|---|---|---|
| 34.8 km (radar starts) | +0.53 | +0.07 | 0.54 km |
| 15.2 km | +0.73 | +0.40 | 0.83 km |
| 3.56 km (before the main) | +0.76 | +3.62 | 3.70 km |
| 1.44 km (radar ends) | +2.70 | +3.52 | 4.43 km |

About 0.7 km is there before the winds matter. Then the drogue leg adds 3.2 km north (14 to 3.6 km)
and the main adds 1.9 km east. Under a chute the capsule drifts with the wind, so the radar's
sideways motion over a height band, divided by the time to fall through it (our clock, within 1.4%
of the radar's, Check 25), is roughly the wind that blew:

| Band (km) | Radar | Revised forecast | SLC balloon |
|---|---|---|---|
| 14 → 10 | +23 / +18 | +22 / +29 | +22 / +21 |
| 10 → 7 | +24 / +22 | +22 / +40 | +24 / +28 |
| 7 → 5.1 | +16 / +8 | +15 / +26 | +18 / +20 |
| 5.1 → 3.6 | +9 / +5 | +12 / +19 | +11 / +8 |
| 3.6 → 2.5 (main) | +4.5 / +2 | +11.5 / +15 | +10 / 0 |
| 2.5 → 1.4 (main) | +4 / +6 | +10.5 / 0 | +2 / +5 |

(Toward east / north, m/s.) The forecast's north wind was about twice what blew on the drogue leg,
and its east wind about 2.5 times on the main.

To rebuild the real flight without fitting to the radar, `slc` and `reconstruct_slc` fly the Salt
Lake City balloon from 12 UTC that morning (University of Wyoming archive, station 72572,
`data/make_slc_winds.py`). It went up about 2 h after landing and about 130 km east, so it's the
nearest measurement of the day's winds, not the winds on the capsule's path.

| Case | Winds | Chutes | From real landing |
|---|---|---|---|
| `revised` | forecast | sequencer | 4.39 km |
| `reconstruct` | forecast | real times | 5.93 km |
| `slc` | SLC balloon | sequencer | **0.94 km** (3.45 km closer) |
| `reconstruct_slc` | SLC balloon | real times | **1.82 km** (4.11 km closer) |

`reconstruct_slc` is the reconstruction proper: real chute times, measured winds. `slc` lands closer
partly by luck: its main opens 440 m lower, so it spends less time where the balloon's east wind is
too strong. The chute times don't change with the winds (481.6 s blind, 469.2 s forced, any table).

What's left:
- **About 0.8–1.0 km, mostly east, is already there at 14 km** in every wind table. It builds
  between 34.8 and 25 km, where the capsule is still slowing near Mach 1. Suspects: the early drag
  (Known gaps) and how Fig. 9 sits on the map (its track ends 0.20 km from the BET landing).
- **The balloon's east wind under the main**: +10 m/s at 3.6–2.5 km against about +4.5 from the
  radar, worth about 1 km. Salt Lake City isn't the Dugway basin.

Two cross-checks, not kept as cases: NARR reanalysis winds over the track (32 km grid, 09 and 12 UTC
blended to 10:05) land 1.96 / 3.12 km off (sequencer / real times). They match the drogue leg best
but blow too hard east near the ground. Winds taken from the radar itself land 0.56 / 1.17 km off,
but those are fitted to the track they're compared with, so they only show what the winds can
explain.

### Drag under the drogue

Before the fix the drogue leg looked 8% fast, but that compared average speeds of runs that opened
the drogue 1.5 km apart. Timed over the band the real capsule fell (31.03 → 3.428 km, BET), the old
model took 318.8 s against 331.3 s: 3.9% too fast. Under a chute the capsule is at terminal speed,
v = √(2mg / ρC_DA), so 3.9% too fast means (331.3 / 318.8)² = 1.08: 8% too little drag area. The
old model matched NASA's pre-flight track (SPK) within 1% below 15 km, so the pre-flight prediction
had the same error.

About 2/3 of the drag area under the drogue is the capsule (C_A·A = 0.45 m²) and 1/3 the drogue.
The drogue number was the spin tunnel's 2.24 ft² (0.208 m²), a test setting judged enough to damp
the capsule, not a flight value. On the 0.83 m disk-gap-band (Cruz & Lingard) that's C_D0 0.385,
and disk-gap-bands run 0.4–0.6. Fitting C_D0 on the forced run:

| C_D0 | Band (flight 331.3 s) | Height at the real main time (flight 3428 m) |
|---|---|---|
| 0.385 (spin tunnel) | 318.9 s | 2941 m |
| 0.45 | 327.1 s | 3266 m |
| 0.50 | 331.3 s | 3503 m |

We use 0.50 (ASSUMPTION, fitted; Check 12 holds the blind run within 1%). The fit can't tell the
drogue from the capsule, but the two capsule-side suspects, the drogue sitting in the wake and
capsule drag falling off with angle of attack, both mean less drag, not more. No source mentions
reefing on either chute, and reefing would only change a few seconds of main inflation anyway.

The main is the published 7.3 m triconical (Cruz & Lingard; OSIRIS-REx flew build-to-print copies)
with C_D0 0.88, the middle of the 0.80–0.96 triconical range. That gives 4.4 m/s at sea level, the
design landing speed, which is now a cross-check instead of an input. At the range's 1.29 km it
lands at 4.67 m/s. (The press kit's 8.2 m is a different diameter, not the nominal one.)

### Ablation

The heat shield loses mass as it heats. How much, and from where, is measured: X-ray CT of the
recovered heat shield shows 6–6.5 mm of recession at the apex and about 3 mm at the edge (McNamara
et al.). Times the flight-lot PICA density over the forebody (266 kg/m³, Covington), that's
0.646 kg, 1.4% of the capsule, centered 0.112 m behind the nose. The sim burns it off in step with
the Sutton–Graves heating: half is gone at 51.4 s, next to peak heating at 52.1 s, and none burns
after the drogue. The cg moves 2.43 mm aft (Check 24).

| | Before | With ablation |
|---|---|---|
| Drogue | 131.11 s | 130.99 s |
| Angle at the drogue | 5.32° | 5.24° |
| Main | 464.57 s | 467.06 s |
| Touchdown | 811.64 s | 816.62 s |
| Distance from real landing | 4.65 km | 4.01 km |

(Measured before the parachute changes.) The timing is the mass: under a chute v ∝ √m, so a
capsule 1.4% lighter falls 0.7% slower, about 2.4 s on each 340 s chute leg. Trim barely notices,
because 2.4 mm is small against a lever arm of tens of centimeters.

## Monte Carlo

```bash
uv run ~/.cargo/bin/elodin monte-carlo run stardust_sim/mc_sim.py \
    --campaign mc/campaign.toml --plan mc/revised_10k/plan.csv --out mc/out/revised_10k
uv run python -m stardust_sim.ellipse       # 99% ellipses, intervals and the paired report, printed
uv run python -m stardust_sim.recovery      # -> out/forecast/
```

About 88 minutes per 1000 runs on 10 workers (each run takes about 52 s). The four campaigns behind
the tables took 35 hours together. Each plan folder has a README with its own command. The campaigns
behind the tables are `pre_entry_10k` and `revised_10k` (seed 11, identical plans except the case,
so paired) and `truth_storm_2k` (seed 12) and `truth_weakened_2k` (seed 13). `ellipse.py` refuses
the paired report unless the two plans match in every column but the case.

The older 1000-run folders predate the damping, the ablation and the new parachute numbers: they fly
C_mq = 0, no mass loss, the spin-tunnel drogue (0.208 m²) and an 8.2 m main with C_D 0.68.
`pre_entry_table2` and `revised_table2` were flown on different seeds, so they aren't paired (their
landings correlate −0.01). Among the older folders, `_att` used Ref 5's wider separation errors and
fixed mass properties, and `_2scale` had no attitude errors at all. Against `_att`, the mass
properties move each landing about 90 m (median) and the ellipses by under 0.1 km. The campaign uses
database port 3240, so an editor left open on 2240 doesn't block it.

What's dispersed:
- entry angle;
- density (two-scale, GRAM-80 scales) and, before the balloon, winds;
- drogue and main drag area, g-switch level and timers (all uniform, ops Table 2);
- baroswitch altitude;
- capsule axial force;
- separation pointing (±0.56°), tip-off rates (±2.83°/s, uniform) and roll rate (±12°/s);
- cg (±0.254 mm radial and axial), inertias (±2/5/5%) and cross products (±0.003 kg m²);
- pitch and yaw damping, C_mq ±0.15 (3σ, Ref 5 Table 2) around the fitted −0.12;
- ablation mass ±10% (3σ, Ref 5 Table 2) around the CT-based 0.646 kg.

The separation and mass lines follow ops Table 2 (3σ). That's every row except the entry
covariance (Ref 6, not published). With the new drogue the nominal is a near tie between the timer
and the baroswitch, and the campaigns split almost evenly: in revised_10k the timer opens the main
in 5193 runs and the baroswitch in 4804.

## Known gaps

- **Downrange ellipses are short** by 7–8 km against ops (37.1 against 45.1 pre-entry). GRAM-95's
  large-scale density fraction isn't published; we use GRAM-80's.
- **Revised crossrange is 3.6 km against 8.2.** Not the entry state (ops Table 3), and not the
  capsule's attitude: dispersing it moved the ellipse by under 0.1 km.
- **Early drag runs 3–7% high** between 55 and 31 km (NRLMSIS vs GRAM-95). This puts the drogue at
  131 s against 137.9 s, and lets the timer beat the baroswitch by 0.5 s. Check 14 sees it against
  the SPK as drag per unit mass 6–12% high from Mach 20 to Mach 2.5, 11% slow at 35 km and 1.6 s late
  at the drogue height. It can't yet say whether density or C_A carries it.
- **The revised winds are too strong below 14 km** against the radar track (Check 25): our forced
  run drifts 2.5 km farther north above 6 km and twice as far below it. Flown on the measured SLC
  winds instead, the landing comes within 0.94–1.82 km ([Reconstruction with measured
  winds](#reconstruction-with-measured-winds)).
- **About 1 km of the reconstruction's miss comes from above 14 km**, mostly east, the same in every
  wind table. Not yet explained.
- **The radar's 5 s sampling is inferred** from the marker gaps (Check 25), not published.
- **The drogue's C_D0 is fitted** to the flight's drogue leg (0.50, inside the disk-gap-band range).
  Witkowski, AIAA 99-1741, should have the design numbers for both chutes but isn't open access.
- **Pitch damping is fitted, not measured.** No paper gives a nominal C_mq; Ref 5 only gives its
  ±0.15 spread. Sweeping −0.15 to +0.15 and comparing mean angle of attack (Ref 5 quotes means,
  not peaks) against Ref 5's simulated nominal (Fig. 5):

  | C_mq | Mach 12 | Mach 2 | Drogue |
  |---|---|---|---|
  | 0 (before) | 1.8° | 5.7° | 7.6° (peak 12.6°) |
  | −0.10 | 1.6° | 3.0° | 3.5° |
  | −0.15 | 1.6° | 2.6° | 3.6° |
  | Ref 5 | ~1.5° | ~2.5° | ~3° |

  We use −0.12 (ASSUMPTION). Ref 5 says its capsule was dynamically unstable near the drogue, so
  the fit matches their angle, not necessarily their physics. Positive values blow up: +0.10 reaches
  30° at the drogue. The trajectory barely notices: the landing moves about 90 m.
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

The `_10k`, `_2k` and `_table2` campaigns fly the switches. (Older folders don't, but that moves
landings by meters.)

## Not modeled

- **Parachute filling** beyond a 1 s linear ramp (PLACEHOLDER: no source measures it), opening
  loads, and attitude under canopy.
- **Ablation's shape change.** The mass and cg move; the aero shape and inertia tensor don't.
- **Ground contact.** The capsule rests on a ground spring after touchdown, with friction that stops
  the sliding and damping that stops the spin (both at 3/s). It's only a floor; scoring ends at the
  first crossing of the surface. The ground is flat at the lake bed's height, not the real terrain,
  which is why the editor lifts the capsule. Following the terrain would change touchdown by a
  fraction of a second and need the campaigns rerun.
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
uv run --with pypdf python -m data.digitize_fig9               # radar track on the chutes (Check 25)
uv run python data/make_gram80_scales.py
uv run --with certifi python -m data.make_slc_winds            # SLC balloon after landing (reconstruction)
uv run --with trimesh python -m data.make_capsule_glb          # editor mesh
uv run python -m data.make_forecast_overlay                    # editor overlay, from mc/out campaigns
```
