# CFD reference audit: do not generate production data

**The apparent Re=200 shedding frequency tracks the tunnel, not the vehicle.** In all 23 available Re=200 records the dominant lift peak lies within 2.07% of the longitudinal quarter-wave prediction, `St_ac = H/(4 sqrt(3) L_tunnel U_lattice)`. A velocity inlet and a pressure outlet approximate opposite acoustic end conditions. This is evidence of acoustic contamination, not proof of an exact eigenmode or absence of weaker physical shedding.

| Re=200, same low-clearance body | measured lift St | predicted acoustic St |
|---|---:|---:|
| Base, lattice .054 (case 00) | .2482 | .2506 |
| Base, lattice .030 (05) | .4530 | .4511 |
| Extended outlet, .054 (04) | .1993 | .1980 |
| Extended outlet, .030 (09) | .3626 | .3564 |

Whole-tunnel mass independently peaks at .24824, .45297, .19926 and .36264 for 00, 05, 04 and 09, respectively (95–100% of non-DC power in the three peak bins). The matching global density oscillation further supports the acoustic interpretation.

The time axis is already in H/U: `interval = stride*U_lattice/H_cells`, hence cycles per interval of dimensionless time gives `fH/U`, not dimensional Hz. Case 05's furthest probe has SD .0008, below the .001 gate. Without the amplitude cutoff all four signals have St .4530 and 97% of non-DC power within one bin of that peak. All three probes in case 10 fail the cutoff, but their unthresholded peaks are .2474–.2476. Do not lower the cutoff or call this steady flow: even agreement across probes and lift does not distinguish a duct mode. Check pressure phase along the tunnel and wake vorticity under changed outlet treatment before assigning a physical St. Do not choose the production cadence from these tones.

## Forces and conservation

On a fluid-to-stationary-body link the incident postcollision population reverses velocity, transferring `+2 f_post c_i` to the body. The reference area per unit depth is nominal body height (`.6/dx`), density reference one; both components divide by `0.5 U_lattice² H_cells`. Only body links contribute. Road stress acts on the fluid but is not added to vehicle force. Resetting solid populations cannot alter the next fluid update, since every solid-to-fluid population is replaced by its bounced fluid link. A uniform pressure offset cancels around the closed contour.

Independent check: case 00 geometry at .030, 192×72; advance 500 steps, integrate the next 1,200. Enclose the body in a rectangular box from one cell below to two cells above it, two cells beyond each end, excluding solid storage. Sum the signed momentum of **streamed populations crossing the outer box** minus the change in fluid momentum inside. No wall/reservoir intersects the box and no body link enters this calculation. Mean `(Cd,Cl)` from the box: `(5.133501, 7.435009)`; direct links: `(5.133503, 7.435012)`. This validates force accounting, not the physical pressure field or production convergence. In archived case 00 mean Cl was +8.209; raw RMS was 8.223; fluctuating RMS is **0.4773**. The large positive mean is real in this simulation, not an RMS amplitude or solely a force sign error. Its physical magnitude remains unvalidated, especially in a three-cell underbody gap.

The Guo reconstruction fixes inlet momentum and outlet density by borrowing interior nonequilibrium stress. Unlike extrapolating all populations, it provides a pressure reference; it is not nonreflecting. Equilibrium-only inlet corners discard stress; the top/bottom updates there are overwritten. Neither long-time stability nor physical shedding follows from finite density alone. Flux now measures the actual change in each reservoir column plus the signed mass that crossed the periodic seam during streaming (excluding locally bounced lower diagonals). For the same force check, in ten 120-step windows mean inlet, outlet and storage changes were 258.988, 256.508 and +2.491 lattice mass units. Maximum `|in−out−Δmass|/mean|in| = 0.00443%` versus the 1% limit. This is a discrete conservation check, not evidence against acoustic reflection or gradual mass drift.

## Archive verdict and reruns

32/60 archives available. The original stationarity flag passed 24, but it used raw RMS of lift in the warmup. The old inlet/outlet resets and warmup block histories cannot be reconstructed from these archives. Both corrected gates therefore fail closed on all 32. Record length passed 17/32, frequency agreement 8/32, Mach 23/32 and density 21/32. In group 00 medium vs fine, relative differences are 0.66% mean Cd, 8.62% fluctuating Cl RMS and 0.047% St; all three profiles differ by <0.43%, but block uncertainty still fails. A grid-converged acoustic peak is not a validated wake frequency.

Run **all 00–59** again if retaining the original matrix, not just the 28 missing. First repeat 00/05 and 04/09 as acoustic controls, then difficult 40/45/48 (low clearance, 40 degrees, Re=1000). If the matrix or boundary changes, regenerate indices with explicit configuration metadata; do not combine new and old archives for certification. Old force/probe traces remain useful for offline analysis. No public dataset or prediction schema changed.

## Stability screen (not production validation)

Same 192×72 base tunnel, 40° slant, .10 m clearance, initially uniform inflow. Six independent runs; sample spatial extrema once per H/U up to 120 H/U (72,000 steps at .030 or 108,000 at .020). This includes startup. All remained finite. `Cs=.16` is an **LBM-LES model change**, not a numerical switch equivalent to direct simulation. In lattice units with filter width one, `tau_eff = (tau0 + sqrt(tau0² + 18 Cs² sqrt(2 Pi:Pi)/rho))/2` using the pre-collision nonequilibrium stress; only the relaxation of regularized stress changes. Default `Cs=0` is unchanged.

| U_lattice | Re (body length) | Cs | sampled density range | max local Mach | first envelope violation (H/U) |
|---:|---:|---:|---:|---:|---:|
| .030 | 1000 | 0 | .9706–1.0338 | .2222 | 44 |
| .030 | 1000 | .16 | .9781–1.0365 | .1479 | 2 |
| .020 | 1000 | 0 | .9861–1.0154 | .1239 | none |
| .020 | 1000 | .16 | .9874–1.0133 | .0912 | none |
| .030 | 800 | 0 | .9703–1.0385 | .1862 | 66 |
| .030 | 600 | 0 | .9788–1.0347 | .1459 | 2 |

**Next pilot: .020 without LES.** Keep Re=200–800 as a *candidate* range; keep 800–1000 OOD on hold. Dropping the cap alone did not eliminate density excursions in the startup-inclusive .030 screen; it is not a substitute for addressing boundary acoustics. .020 already met both bounds at Re=1000 without changing the governing model. None of this establishes 30 cycles, a converged fluctuating force, acoustic independence or stability throughout a production-length record. In the long .030 archived case 46 (medium grid), Mach reached .2175 and density .9584–1.0565; a finite archive is not a passing reference. Reconsider a cap using long matched-grid runs *after* treating the outlet. If LES is subsequently adopted, use a separate model ID/metadata and repeat the grid study; do not mix LES and non-LES records.

Reproduce from the simulator package: `uv run python -m pilot.stability`; `uv run python -m pilot.analyze --in-dir "$KIROCREW_SCRATCH/pilot" --out-dir .verify/audit`; `uv run pytest -q`. The JSON and Markdown outputs from the analyzer are local generated evidence, not tracked source.

## v3 changes and evidence: external acoustic absorbers

The 60-case numbering and commands above describe the **superseded** audit. The new private solver ID is `d2q9-reg-sponge-v3:pad=2.0:ramp=5.0:Cs=0.0`. Molecular viscosity, body geometry, force normalization and wake stations are unchanged. The default lattice speed is .020; there is no LES and no extra speed-control lane. The controlled acoustic experiment compares boundaries at the **same** .020 rather than attributing a speed change to the absorber.

Each end gains 2H of external fluid cells. From the scored interface toward the reservoir, cell-centre depth `z=(j+0.5)/N` increases from 0 to 1, with `N=round(2H/dx)`. After streaming and the outer velocity/pressure boundary update, each layer blends all nine populations as `f ← f + sigma*(feq(1,Udrive,0)−f)`; `sigma=1−exp(−18*z²/(sqrt(3)*N))`. The acoustic attenuation integral is approximately six per traversal in the continuum plane-wave limit; the actual reflection is measured below. The interior has zero damping. The fluid starts at rest; inlet, moving road and sponge target use `Udrive/U=(1−cos(pi*t/5))/2` for `0≤t≤5` in H/U, then 1. Force/field units always use the final U. This is an absorbing layer, not an exact radiation condition.

The base scored rectangle stays 6.4×2.4 m. At medium resolution the computational mask is 352×96, saved fields/mask are 256×96, and profiles/probes are still .5, 1 and 2H behind the tail. The height and outlet-sensitivity cases retain their deliberately larger *physical* rectangles. `mass` and signed face fluxes refer to the scored rectangle; `total_mass` includes both sponges. `pressure_sections` is the fluid-only lateral mean gauge pressure at x/L≈.10, .35, .65, .90 of the scored rectangle. Physical domain limits and public dataset keys did not change. Private archives carry the model string; assembled public truth and forces preserve it in the ZIP comment without exposing new predictor inputs.

**Isolated reflection, independent of startup.** Empty coarse tunnel at U=.020, no ramp for either treatment, same Gaussian density amplitude .001, width .3H, launched 4H from each physical end. A mid-height probe 2H from the end separates linear incident/returned characteristics `c_s δρ ± δu` after subtracting a matched unperturbed run. Peak returned/incident amplitude: **inlet .9398 → .00270; outlet .8780 → .00259** (bare boundary → external sponge). This measures a normal-incidence pulse, not a general reflection coefficient for a turbulent wake. Reproduce: `uv run python -m pilot.acoustics --out-dir .verify/acoustics-v3 --pulse-only`.

### What survives the outlet-length test?

Eight matched coarse runs used Ulat=.020 and Cs=0. At each Reynolds number and length, **before** means bare, impulsive boundaries and **after** means sponges plus ramp. Re=200 uses corner 0; Re=1000 uses difficult corner 4. The body and all three wake probes stay put. Records cover t=108–180 H/U at .25 H/U/sample (288 samples; ΔSt=.01389). The eight runs finished together in under 11 minutes on eight workers of the 16-core ARM64 host. This is a boundary test, not the full pilot.

Mass amplitude is the standard deviation of the **whole** fluid mass in lattice units, including both added layers in the after case. Spectra use mass per fluid cell, linear detrending and a Hann window. The old duct band is centred on `St=H*c_s/(4*Lcore*Ulat)` with half-width `max(10% of St, 2 bins)`. All three power ratios below are **after divided by before** at the same Re, length and speed: strongest single bin within the band, power summed over the band, and summed power restricted to the identical scored volume. Smaller is better for rejecting this mode.

| Re | downstream length factor | whole mass SD, before → after | bare mass peak St | peak power ratio | band power ratio | scored-volume band ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 200 | 1.0 | 1.351 → .000244 | .681 | 4.69e−10 | 1.15e−9 | 1.86e−9 |
| 200 | 1.5 | 2.930 → .000319 | .542 | 1.77e−10 | 4.31e−10 | 6.34e−10 |
| 1000 | 1.0 | 8.378 → .1091 | .639 | 5.98e−9 | 1.71e−8 | 3.50e−8 |
| 1000 | 1.5 | 59.14 → .8610 | .542 | 4.03e−8 | 7.04e−8 | 1.21e−7 |

**Pressure phase:** At each run's strongest old-band mass bin, section phases in degrees relative to x/L=.10, in order `.10/.35/.65/.90`, are:

| Re | length | bare phase | treated phase | pressure bin RMS at first station, bare → treated (Pa) |
|---:|---:|---|---|---:|
| 200 | 1.0 | 0 / 2 / 3 / 4 | 0 / 9 / 3 / 32 | 12.0 → .00045 |
| 200 | 1.5 | 0 / 2 / 3 / 3 | 0 / −131 / −12 / 172 | 20.6 → .00059 |
| 1000 | 1.0 | 0 / 2 / 8 / −2 | 0 / 42 / 93 / −82 | 1319 → .052 |
| 1000 | 1.5 | 0 / 0 / 1 / 9 | 0 / 44 / 114 / −102 | 11591 → 1.81 |

The bare pressure field is nearly in phase and strongest upstream; its frequency shifts when the outlet moves. Together with the isolated pulse result, this supports a standing duct mode. The treated residual is too weak to infer a propagation speed from its phase. Power in the predicted *padded-length* quarter-wave band also stays small: at base/long, treated whole-mass power per cell squared is 9.38e−18/1.83e−17 at Re=200 and 1.47e−14/1.66e−12 at Re=1000. Mean velocity at the scored inlet is .9954/.9959 of target at Re=200 and .9920/.9923 at Re=1000; the outer reservoir imposes U, not an exact scored-face velocity.

**No outlet-independent physical shedding frequency was established.** At Re=200 bare lift follows the duct (.683 → .546 St); after treatment none of the four signals has a resolved peak at either length, and the three probe SDs are ≤1.1e−5 U. At Re=1000 the bare long-tunnel probes agree at .542–.543 St (the duct). After treatment the base has fluctuations (lift SD .820, probe SD .0092–.0244 U) but no accepted peak. In the long tunnel lift peaks at 1.972, very close to the sampling Nyquist St=2, and only the middle probe resolves .031 (just 2.2 cycles). Neither is corroborated across lengths or signals. Do not interpret this as proof of steady flow or use either frequency as a shedding label. Keep production on hold; run the new pilot, inspect longer records, and if the near-Nyquist feature persists repeat the affected case at finer temporal sampling before assigning a physical frequency. Do not relax the 30-cycle gate.

Reproduce the eight traces in a fresh directory with `OPENBLAS_NUM_THREADS=1 uv run python -m pilot.acoustics --out-dir .verify/acoustics-v3`. Add `--report-only` to recompute metrics without simulating. The full pilot analyzer also reports mass power, section phases and a separate descriptive outlet-frequency comparison with a one-bin uncertainty floor.

### Pilot submission (not submitted)

Rebuild the ARM64 CFD image from this commit. Use the solver job definition and queue, inherited `DATA_BUCKET`, `MODE=pilot`, fresh `RUN_ID=pilot-v3-sponge-001`, **no `CASE_LIST`**, array size **30**, **2 vCPU, 4096 MiB**, `OPENBLAS_NUM_THREADS=1`, and submit-time `attemptDurationSeconds=86400` (24 h; override the old 30-minute default). Leave the image entry point intact; it reads `AWS_BATCH_JOB_ARRAY_INDEX` and uploads `runs/$RUN_ID/scenarios/pilot/case-NN.npz`. Each child runs the module `pilot.run_pilot` with `--index $AWS_BATCH_JOB_ARRAY_INDEX`, no `--smoke`, `--cadence .3`, `--min-st .05`. Download all children into a fresh directory and run `uv run python -m pilot.analyze --in-dir .verify/pilot-v3 --out-dir .verify/pilot-v3-report`. Mixed/missing solver IDs, stale 30–59 files, and conflicting per-index config metadata are rejected. Incomplete homogeneous sets produce a failing report.

`CASE=5*corner+config` (00–29). Ordered `(m/s, degrees, m)` corners are `(10,0,.10)`, `(10,0,.25)`, `(10,40,.25)`, `(50,0,.10)`, `(50,40,.10)`, `(50,40,.25)`. Config 0/1/2 = base resolutions 1.5/2/3; 3 = medium with 1.5× height; 4 = medium with 1.5× length **behind the tail**, not 1.5× total length. Each archive includes the physical parameters, corner/config IDs, resolution, lattice speed, geometry factors, ramp, pad, LES coefficient and actual sampling interval. Existing v2 archives are not eligible for this matrix.

### Per-case runtime estimate at .020

Local ARM64, process restricted to two CPUs, `OPENBLAS_NUM_THREADS=1`; a fresh process per shape, 64 warmup steps, median of three 128-step samples. These are **projections for one case**, not timed full sweeps or cloud guarantees. Both columns include ten scored-domain flow-throughs and nine stationarity cycles at nominal St=.2; pilot adds 600 H/U, production adds 160 frames at .3 H/U. Additional stationarity blocks, measurements and output cost extra. Independent acoustic jobs also ran on this host; rebenchmark on the deployed instance if exact provisioned cost matters.

| Config | core → computational grid (x×y) | ms/step | pilot hours | production hours |
|---|---|---:|---:|---:|
| coarse | 192×72 → 264×72 | 3.118 | .586 | .156 |
| medium | 256×96 → 352×96 | 5.313 | 1.331 | .354 |
| fine | 384×144 → 528×144 | 11.734 | 4.410 | 1.171 |
| tall medium | 256×144 → 352×144 | 7.726 | 1.936 | .514 |
| long medium | 324×96 → 420×96 | 6.188 | 1.609 | .470 |

Reproduce: `OPENBLAS_NUM_THREADS=1 taskset -c 14,15 uv run python -m pilot.run_pilot --bench` (choose two permitted cores on another host).
