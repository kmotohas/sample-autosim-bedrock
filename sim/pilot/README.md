# Moving-road tunnel pilot

Run from the `sim` package directory. The setting is a closed vehicle tunnel, not
unconfined flow. Do not generate production data until a validated lattice speed
and cadence have been selected. The smoke mode is deliberately not scientific.

```
uv sync --locked
mkdir -p .verify
uv run python -m cfd.scenarios_v2 > .verify/manifest.json
taskset -c 0,1 uv run python -m pilot.run_pilot --bench
taskset -c 0,1 uv run python -m pilot.run_pilot --index 0 --smoke --out-dir .verify/smoke
uv run python -m pilot.analyze --in-dir .verify/smoke --out-dir .verify/smoke-report
```

Batch: submit **60 array children** numbered 0–59 with the following container
command, mounting `/results` as a shared persistent output directory. Alternatively
pass one explicit `--index N`. Run the second command once, after collecting all
60 archives. No AWS provisioning or submission is performed by these modules.

```
uv run python -m pilot.run_pilot --out-dir /results/pilot
uv run python -m pilot.analyze --in-dir /results/pilot --out-dir /results/report
```

`pilot.json` contains the numerical evidence; `pilot.md` labels the decisions.
A missing case, smoke record or unresolved frequency is not a pass. The analyzer
writes a failure report rather than exiting early. Overall PASS requires a complete
matrix and at least one speed passing all its gates. Inspect `by_lattice_speed`
before selecting a production configuration.
For each of six conditions, both lattice speeds (0.054, 0.03) use three base grids
and two medium-grid perturbations: 1.5 times the tunnel height or 1.5 times the
length *behind* the vehicle. `CORNERS` in the runner is the ordered list in SI
units. Use six of eight endpoint combinations, omitting the opposing corners
(10, 40, .10) and (50, 0, .25). Every factor occurs at each extreme three times;
both highest-Re/lowest-clearance roof angles and the all-min/all-max cases remain.
Use only in-training-range pilot conditions to choose the common saved cadence.

## Observables and uncertainty

- Profiles are streamwise `u/U`, and probes are lateral `v/U`, at 0.5, 1 and
  2 body heights behind the tail. Linear interpolation fixes coordinates across
  grids; probes sit halfway up the body. Profile comparisons use 72 common
  heights over the original tunnel height and relative Euclidean error at each
  section. Reported relative differences use the reference (fine or unperturbed)
  norm, not the smaller of two values.
- See [the reference audit](AUDIT.md) before interpreting a spectral peak as shedding.
  `metrics.cl` is the RMS of lift about its record mean; `mean_cl` is separate.
  Stationarity likewise centers lift within each block; the three probes retain their raw RMS.
  `duct_quarter_wave_st` is a diagnostic comparison, not a measured shedding frequency.
- Gauge pressure is `1.2*(U/Ulat)^2*(rho_lat-1)/3`. Velocities are m/s in x-right,
  y-up order. Momentum-exchange forces use `0.5*Ulat^2*H_cells`. Recorded mass and
  cumulative inlet/outlet transfers are in lattice mass units. The flux check is
  maximum absolute inter-frame imbalance, including storage, divided by mean
  absolute frame inlet transfer. `flux_version=2` measures the actual reservoir resets;
  legacy records have no recoverable flux and cannot pass. 1% is a declared diagnostic tolerance, not a
  threshold specified by the experiment plan. Mach and density extrema are spatial
  extrema at recorded instants, not bounds between frames.
- A Hann-windowed, log-power-interpolated peak needs at least 12 samples, signal
  standard deviation ≥0.001, and an interior peak above bin one. For Cl and the
  three normalized probes: steady = all standard deviations <0.001; weak = none
  reaches 0.01 or no active signal has a resolved peak; periodic = all active
  signals concentrate ≥65% of power within ±1 bin and their frequency spread
  is ≤10% of their median. Other resolved active records are multimode.
- Stationarity compares the range across three contiguous blocks against
  `0.01 + 0.02*min(abs(block metric))` for mean Cd and all four RMS signals.
  The initial/fallback block spans three nominal cycles at St=0.2. A resolved
  peak sets the next block length. Unresolved nonquiet records enlarge the block
  up to three periods at `min_st` and cannot claim stationarity. The generator flags exhaustion; assembly rejects
  flagged records. Pilot frequency gates never substitute the nominal St for data.
- Pilot record length covers 30 cycles at the configured lower frequency
  (`--min-st .05` default). The gate independently requires ≥30 observed cycles
  in Cl and all probes; if slower, rerun that index with a lower `--min-st`.
  Frequency uncertainty is the sample SD over complete three-cycle blocks.
  Compare Cl/probe differences to the quadrature sum of their block SDs. Report
  block SD (not SEM) for each grid quantity. Missing or unresolvable evidence fails.
- Three-grid order solves the unequal-ratio Richardson equation. Null means
  unresolved/nonpositive order or nonmonotone scalar convergence, not order zero.
  No pass threshold applies to observed order or the domain sensitivity deltas.

## Estimated compute budget

Local ARM64 host, process pinned to cores 0 and 1, NumPy solver, median of three
50-step samples per grid/speed after 10 unmeasured steps. Hours are projections
for one condition, not elapsed validation runs. They assume ten flow-throughs,
nine cycles at St=0.2 to establish stationarity, and then either 30 cycles at
St=0.05 (pilot) or 160 frames spaced by 0.3 H/U (production). Extra stationarity
blocks, diagnostic sampling and filesystem I/O increase the actual wall time.

| Grid | Lattice speed | ms/step | Pilot hours | Production hours |
|---|---:|---:|---:|---:|
| 192×72 | .054 | 1.751 | .122 | .032 |
| 192×72 | .030 | 1.452 | .182 | .048 |
| 256×96 | .054 | 2.587 | .240 | .064 |
| 256×96 | .030 | 2.401 | .401 | .107 |
| 384×144 | .054 | 5.401 | .752 | .200 |
| 384×144 | .030 | 4.937 | 1.237 | .329 |

## Production interface (after pilot approval)

```
uv run python -m cfd.run_scenario_v2 --split train_pool --index 0 --cadence .3 --out /results/private
uv run python -m cfd.assemble_v2 --split train_pool --in-dir /results/private --out-dir /results/assembled
```

Run the first command for every index (or omit `--index` in a Batch array sized
for that split). The interval rounds to an integer number of lattice steps once
per grid and speed, identically for all physical conditions on that configuration.
`dt` uses the actual stride. The first 16/38/96/192/384 training rows are nested
subsets. Unit-hypercube seeds 1701–1705 are split-specific. OOD pairs minimize
Euclidean distance in the other two range-normalized coordinates. Shape repair
jitters inside the original LHS strata; use the selected production grid for the
manifest. The assembled trajectory archive excludes force and diagnostic keys;
keep the separate forces archive and private scenario directory outside method access.
