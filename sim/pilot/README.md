# Moving-road tunnel pilot

**Submission on hold after the shedding map.** No production Reynolds/clearance/slant range is qualified.
Do not submit the previously prepared 30-child Batch array. The commands below describe its historical
design and local smoke checks; non-smoke pilot and production CLIs now require `--diagnostic-only`
to run an unqualified control. See the shedding map in `AUDIT.md` for the 30 individual observations.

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

Historical Batch configuration (not approved): `MODE=pilot`, a fresh `RUN_ID`, 30
array children (0–29), and no `CASE_LIST`. For an intentional local control, use
the commands below, replacing `--index 0` with the intended control index.

```
uv run python -m pilot.run_pilot --diagnostic-only --index 0 --out-dir /results/diagnostic-control
uv run python -m pilot.analyze --in-dir /results/diagnostic-control --out-dir /results/diagnostic-report
```

`pilot.json` contains the numerical evidence; `pilot.md` labels the decisions.
A missing case, smoke record or unresolved frequency is not a pass. The analyzer
writes a failure report rather than exiting early. Overall PASS requires a complete
matrix and at least one speed passing all its gates. Inspect `by_lattice_speed`
before selecting a production configuration.
For each of six conditions, the single lattice speed .020 uses three base grids
and two medium-grid perturbations: 1.5 times the tunnel height or 1.5 times the
length *behind* the vehicle. `CORNERS` in the runner is the ordered list in SI
units. Use six of eight endpoint combinations, omitting the opposing corners
(10, 40, .10) and (50, 0, .25). Every factor occurs at each extreme three times;
both highest-Re/lowest-clearance roof angles and the all-min/all-max cases remain.
Index = `5*corner + config`, with `config` = coarse, medium, fine, tall-medium,
long-medium in that order. Incompatible solver versions, case metadata, and
out-of-matrix archive names are rejected, not silently filtered. Use only
in-training-range pilot conditions to choose the common saved cadence.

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
  absolute frame inlet transfer. `flux_version=3` measures populations crossing the
  scored core faces, excluding sponge sources. `total_mass` separately includes
  both absorbing layers. 1% is a declared diagnostic tolerance, not a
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

The current padded-grid estimates are in [the audit](AUDIT.md). `--bench`
measures each shape in a fresh process to avoid cross-case allocator effects.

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
