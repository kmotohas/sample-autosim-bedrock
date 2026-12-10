# CFD reference audit: do not generate production data

**Submission decision: hold.** The shedding map at the end of this report supersedes the earlier 30-child pilot submission instructions.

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

### Historical pilot submission (superseded; do not submit)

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

## Shedding map: should we fund the full pilot?

This screen varies viscosity to set **body-length** Re_L. Height-based Re_H = Re_L/3: the five rows of six geometries span Re_H = 100, 200, 300, 400 and 500. Each run uses the same padded v3 solver, moving ground, Ulat=.020 and Cs=0. The coarse scored grid is 192×72; its body is 18 cells high. These are deterministic 2-D results for this geometry and blockage, not an estimate of a 3-D vehicle's critical Reynolds number.

**What qualifies.** Three probes measure vertical velocity at .5, 1 and 2H aft of the body. Probe RMS includes steady deflection; probe *fluctuation* RMS removes the mean. The lift metric is the RMS of mean-subtracted Cl. Adjacent lattice-step forces are averaged to suppress the odd/even numerical component; raw half-differences are retained. Samples are .2 H/U apart (Nyquist St=2.5). The search does not restrict peaks to an expected frequency. A dash denotes an unresolved primary peak, not zero. In particular, a high-frequency lift-only peak is not evidence of a wake.

Start looking for stationarity after ten scored-tunnel flow-throughs (106.8 H/U). Three consecutive 15 H/U blocks must agree in mean Cd, lift fluctuation RMS, and each probe RMS within `0.01 + 0.02*min(|block level|)`. A 160 H/U record gives 16–48 cycles for St=.1–.3 and bin width .00624. Twelve coarse cases not settled by the first timeout were repeated with a longer spin-up. If the settling cap is nevertheless exhausted, continue the same forward-only test on the saved history and explicitly label any shorter usable suffix or nonstationary diagnostic; never infer stationarity from a peak. Density and Mach are whole-computational-domain extrema at sampled instants, not between samples.

The screen requires: finite and within the plan's recorded density [.97,1.03] and Mach ≤.2 limits; settled; all four primary frequencies resolved and their spread ≤5% of their median; ≥15 observed cycles and ≥65% of non-DC Hann-window power in the peak ±1 bin for **each** signal. Lift and at least one probe require fluctuation RMS ≥.01, and every probe ≥.001 U. The 5% and amplitude checks are operational screen criteria, not claims about a universal physical onset; the full pilot's 30-cycle/block-uncertainty test would still be required. A harmonic in a downstream probe can indicate an oscillatory wake, but does not count as four-way primary-frequency agreement.

**Submission and cost:** No production `Re_L(U)`, ground-clearance interval, slant interval or LES closure is recommended on the evidence of this screen. Submit **no Batch job**: zero children, no `RUN_ID`, no `CASE_LIST`; zero new cloud hours for this decision. Do not attempt an AWS Batch array of size zero. The previous 30-child array is a diagnostic matrix only (`CASE=5*corner+config`). At Ulat=.020 on the two-vCPU ARM64 benchmark above, its projected per-case times remain .586 / 1.331 / 4.410 / 1.936 / 1.609 h for coarse / medium / fine / tall / long. Running all six corners would cost about **59.2 child-hours (118.5 vCPU-hours)**, excluding extra stationarity blocks and I/O. Medium production projects to .354 h/case; production is not approved. The original experimental `Re_L=20U` design remains reproducible, not endorsed. The manifest explicitly has no approved ranges, diagnostic controls require `--diagnostic-only`, and the new design ID is independent of the unchanged solver ID. A bumped study design rejects older private records while retaining the public array-key contract.

**Reproduction** (working directory: simulator package; set `OPENBLAS_NUM_THREADS=1`, use fresh output directories):

```
uv run python -m pilot.shedding --workers 16 --out-dir .verify/shedding
uv run python -m pilot.shedding --workers 12 --out-dir .verify/shedding-extended --points 6 7 12 13 16 17 19 24 26 27 28 29 --settle-extra 240
uv run python -m pilot.shedding --workers 2 --out-dir .verify/shedding --resolution 2 --points 18 29
uv run python -m pilot.shedding --workers 1 --out-dir .verify/shedding --resolution 2 --points 6
uv run python -m pilot.shedding --report-only --out-dir .verify/shedding --extension-dir .verify/shedding-extended
```

### Individual records

The full local study (30 coarse points, 12 extended spin-ups, three medium controls; at most 16 processes computing at once) took **under 73 minutes wall time** including setup, 01:03–02:16 UTC. No cloud work was submitted. The only four-way coarse agreement, Re_L=600, G=.10 m, 0°, had St=.384 and 61 measured cycles, but every probe's fluctuating RMS was ≤.0052 U. As an additional control, its medium run failed stationarity and the four primary frequencies split to .139/.0374/.044/.261. The common coarse peak therefore has no grid-stable confirmation even if the probe-amplitude rule is relaxed.

**Result: 30/30 finite, within density/Mach limits and stationary; 0/30 robust.** No coarse geometry or Reynolds point was trimmed. All final coarse records contain the full 160 H/U **after** settling (latest start 331.8 H/U). Across all recorded frames and all coarse conditions, density is .997217–1.001956 and maximum Mach .08179. Including sampled startup, the combined envelope is .991067–1.014286 and Mach ≤.09862. Only three conditions yielded four identifiable primary frequencies; only one agreed across the four channels. Removing the .01 probe-amplitude requirement alone changes the result to **1/30**, nowhere near 80%. The other conditions are not all physically steady: some have weak, harmonic or multiple modes.

**Refinement matters.** At Re_L=1200, G=.10 m, 0°, coarse lift/P1/P2 measure St≈.111; P3 is below the amplitude cutoff. On the medium grid the four primary values are .383/.086/.468/.086: the apparent common frequency does not survive. At Re_L=1500, G=.25 m, 25°, coarse lift/P1/P2 are .1684/.1687/.1683 and P3 is predominantly the second harmonic (.3365). At medium resolution the first three become .272/.272/.272, about **38% different from the medium reference**, versus the requested 3%; the last probe's primary peak is low-frequency drift. These are diagnostic controls, not two certified shedding cases. There were no robust coarse cases eligible for a positive convergence claim.

**Design decision.** For the candidate `Re_L=30U`, the measured ID nodes U=10/20/30/40 m/s have **0/24** robust cases; the OOD upper endpoint U=50 m/s is numerically stable at all six shapes but **0/6** robust. No tested clearance or slant subset contains a robust point. Neither sparsely sampled endpoints nor absence of a detected peak establish continuous physical stability or absence of all shedding. Do not switch to LES: **zero** Cs=0 cases diverged, so none met the requested trigger for Cs=.10–.16; there is no LES evidence for qualifying a production range. The next useful experiment is a known-shedding bluff-body control in the same solver, followed by a paired change in ground clearance or tunnel height to test confinement. Keep the physical geometry, measurement points and sampling interval matched across grids before committing to a redesigned study.

**Per-condition measurements.** In the table, agreement means all four primary frequencies agree; it does not imply the peaks have sufficient amplitude, concentration or cycles. Values in the grid comparisons below the table are absolute frequency changes divided by the medium-grid value, ordered lift/P1/P2/P3; a missing partner is a dash.

| Re_L | G (m) | slant (°) | r | Cs | finite / density-Mach / settled / agree / robust | window H/U | ρ min–max | Mach max | St lift/P1/P2/P3 | probe RMS/U P1/P2/P3 | probe fluct. RMS/U P1/P2/P3 | lift fluct. RMS |
|---:|---:|---:|---:|---:|---|---:|---|---:|---|---|---|---:|
| 300 | 0.1 | 0 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99817–1.00124 | 0.0643 | 0.758/—/—/— | 0.0134/0.00739/0.000596 | 7.16e-06/9.96e-06/1.49e-05 | 0.00121 |
| 300 | 0.1 | 25 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99816–1.00124 | 0.0644 | 0.885/—/—/— | 0.0115/0.00834/0.00157 | 5.29e-06/6.14e-06/2.37e-05 | 0.00112 |
| 300 | 0.175 | 0 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99791–1.00111 | 0.0653 | 1.73/—/—/— | 0.0166/0.00136/0.0119 | 8.76e-06/2.03e-05/3.21e-05 | 0.0014 |
| 300 | 0.175 | 25 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99790–1.00111 | 0.0654 | 1.79/—/—/— | 0.0149/0.00231/0.00997 | 2.11e-05/1.69e-05/1.67e-05 | 0.00134 |
| 300 | 0.25 | 0 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99812–1.00110 | 0.0642 | 2.4/—/—/— | 0.0215/0.0108/0.012 | 1.15e-05/1.76e-05/2.87e-05 | 0.001 |
| 300 | 0.25 | 25 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99810–1.00109 | 0.0644 | 2.43/—/—/— | 0.0182/0.0114/0.00953 | 2.17e-05/2.99e-05/5.15e-05 | 0.00117 |
| 600 | 0.1 | 0 | 1.5 | 0 | Y/Y/Y/Y/N | 160 | 0.99814–1.00145 | 0.0725 | 0.384/0.384/0.384/0.384 | 0.104/0.0329/0.0243 | 0.00146/0.00453/0.00511 | 0.824 |
| 600 | 0.1 | 0 | 2 | 0 | Y/Y/N/N/N | 160 | 0.99788–1.00184 | 0.0678 | 0.139/0.0374/0.044/0.261 | 0.0486/0.0282/0.023 | 0.0253/0.0146/0.0134 | 0.855 |
| 600 | 0.1 | 25 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99818–1.00144 | 0.0724 | 0.384/0.192/0.384/0.384 | 0.0969/0.0298/0.03 | 0.00177/0.00496/0.00633 | 0.905 |
| 600 | 0.175 | 0 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99746–1.00124 | 0.0741 | 0.0223/—/—/0.599 | 0.00343/0.00332/0.00109 | 0.000262/0.0003/0.00104 | 0.00561 |
| 600 | 0.175 | 25 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99749–1.00122 | 0.0739 | 0.594/—/—/0.594 | 0.00381/0.00268/0.00309 | 0.000367/0.000411/0.00101 | 0.00521 |
| 600 | 0.25 | 0 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99747–1.00127 | 0.0754 | 2.37/—/—/— | 0.263/0.0118/0.00427 | 0.000263/7.09e-05/5.02e-05 | 0.00153 |
| 600 | 0.25 | 25 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99751–1.00130 | 0.0750 | 2.34/—/—/— | 0.306/0.0107/0.00386 | 0.000155/7.09e-05/3.71e-05 | 0.00147 |
| 900 | 0.1 | 0 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99810–1.00171 | 0.0797 | 0.179/—/—/— | 0.232/0.164/0.023 | 0.000314/0.000549/0.000389 | 0.00376 |
| 900 | 0.1 | 25 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99806–1.00170 | 0.0799 | 0.179/—/—/— | 0.23/0.162/0.0224 | 0.000426/0.000724/0.000453 | 0.00519 |
| 900 | 0.175 | 0 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99748–1.00166 | 0.0780 | 1.7/—/—/— | 0.193/0.183/0.00402 | 0.00042/0.000396/0.00119 | 0.0015 |
| 900 | 0.175 | 25 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99749–1.00166 | 0.0778 | 1.7/—/—/— | 0.206/0.175/0.00932 | 0.00037/0.000409/0.00152 | 0.00155 |
| 900 | 0.25 | 0 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99726–1.00157 | 0.0794 | 2.35/—/—/— | 0.401/0.0379/0.00214 | 0.000911/9.25e-05/7.55e-05 | 0.00139 |
| 900 | 0.25 | 25 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99735–1.00160 | 0.0786 | 2.36/—/—/— | 0.377/0.035/0.00609 | 0.00132/0.000155/0.000228 | 0.00145 |
| 1200 | 0.1 | 0 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99841–1.00178 | 0.0768 | 0.111/0.111/0.111/— | 0.297/0.152/0.0114 | 0.00397/0.0019/0.000953 | 0.0228 |
| 1200 | 0.1 | 0 | 2 | 0 | Y/Y/Y/N/N | 100 | 0.99709–1.00176 | 0.0836 | 0.383/0.086/0.468/0.0857 | 0.0426/0.0094/0.0253 | 0.00699/0.00622/0.0202 | 0.043 |
| 1200 | 0.1 | 25 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99844–1.00175 | 0.0772 | 0.113/0.113/0.113/— | 0.298/0.153/0.0118 | 0.00297/0.00158/0.00067 | 0.0185 |
| 1200 | 0.175 | 0 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99728–1.00186 | 0.0808 | 1.66/—/—/— | 0.338/0.159/0.0109 | 0.000779/0.000881/0.0017 | 0.00173 |
| 1200 | 0.175 | 25 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99729–1.00182 | 0.0807 | 1.66/—/—/— | 0.359/0.161/0.022 | 0.000841/0.00029/0.00139 | 0.00168 |
| 1200 | 0.25 | 0 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99725–1.00177 | 0.0795 | —/—/—/— | 0.0703/0.711/0.142 | 0.00638/0.00176/0.00178 | 0.00483 |
| 1200 | 0.25 | 25 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99731–1.00182 | 0.0790 | —/—/—/— | 0.0101/0.741/0.155 | 0.00931/0.0035/0.00139 | 0.00504 |
| 1500 | 0.1 | 0 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99784–1.00182 | 0.0795 | 0.207/0.207/—/0.459 | 0.385/0.171/0.0111 | 0.0163/0.00861/0.00521 | 0.0819 |
| 1500 | 0.1 | 25 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99785–1.00183 | 0.0795 | —/—/—/0.468 | 0.392/0.188/0.0177 | 0.0233/0.0139/0.00717 | 0.0976 |
| 1500 | 0.175 | 0 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99722–1.00195 | 0.0818 | 1.67/—/—/— | 0.413/0.167/0.0254 | 0.000671/0.00122/0.00147 | 0.00188 |
| 1500 | 0.175 | 25 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99722–1.00196 | 0.0818 | 0.498/0.498/—/— | 0.413/0.173/0.0254 | 0.00138/0.00107/0.002 | 0.00343 |
| 1500 | 0.25 | 0 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99728–1.00193 | 0.0789 | 2.28/—/—/— | 0.0472/0.891/0.192 | 0.000337/0.000243/0.000499 | 0.00148 |
| 1500 | 0.25 | 25 | 1.5 | 0 | Y/Y/Y/N/N | 160 | 0.99732–1.00189 | 0.0784 | 0.168/0.169/0.168/0.337 | 0.05/0.928/0.218 | 0.05/0.0678/0.0161 | 0.264 |
| 1500 | 0.25 | 25 | 2 | 0 | Y/Y/Y/N/N | 160 | 0.99777–1.00173 | 0.0730 | 0.272/0.272/0.272/0.0142 | 0.0972/0.227/0.331 | 0.00411/0.0124/0.0114 | 0.0166 |

- Point 6: grid check NOT CONFIRMED; relative frequency changes 1.76/9.26/7.73/0.468
- Point 18: grid check NOT CONFIRMED; relative frequency changes 0.711/0.286/0.764/—
- Point 29: grid check NOT CONFIRMED; relative frequency changes 0.38/0.379/0.381/22.6

## Known-shedding control: cylinder before vehicle

**Reference.** Qu et al., [*Quantitative numerical analysis of flow past a circular cylinder at Reynolds number between 50 and 200*](https://doi.org/10.1016/j.jfluidstructs.2013.02.007), Table 3, give `(St, mean Cd, fluctuating Cl RMS)` = `(0.1649, 1.317, 0.2224)` at Re_D=100 and `(0.1958, 1.316, 0.4678)` at Re_D=200 for two-dimensional flow. Their domain heights are 120D and 100D, respectively; the control is a finite slip channel, not an unbounded far field. These St values lie within the requested 0.164–0.166 and 0.19–0.20 bands; see also [Williamson (1996)](https://doi.org/10.1146/annurev.fl.28.010196.002401) and [Henderson (1995)](https://doi.org/10.1063/1.868459). The separate Schäfer–Turek confined benchmark uses a different inflow, wall condition and normalization; its target is not substituted for the unconfined target.

**Setup.** `python -m pilot.control cylinder OUT --duration 210 --workers 4` runs a cell-centred, 20-cell-diameter cylinder at 10% blockage, at Re_D=100 and 200. Cylinder centre 4D downstream of the scored inlet; scored length 15D; two additional 2D sponge layers. Free-slip upper **and lower** walls; no road. Same physical-tunnel driver, half-way body bounce-back, Guo open faces, sponge, five-D/U inflow ramp, Ulat=0.020 and Cs=0 as the vehicle. Viscosity is Ulat·D/Re_D (0.004 and 0.002), **not** based on vehicle length. A single localized transverse pulse of at most 0.02U at t=5D/U breaks exact reflection symmetry; it is never reapplied. Matched BGK controls change only collision. A second `--factor 1.5 --collision regularized --duration 170` run reduces blockage to 6.67% with the same cylinder and downstream length. Archives identify both the boundary/solver family (`solver`) and actual collision (`collision`); diagnostic BGK and cylinder runs are not production archives.

**Measurement.** Sample every 0.25D/U. Force is the mean of consecutive opposite-parity steps; St is computed independently from lift and centreline v/U at 0.5D, 1D and 2D behind the trailing edge. Cd and Cl use ½ρU²D per unit span. Start after three stationary blocks of about three reference periods and at least 60D/U. Compare all four St estimates with the reference using the specified ±5%; require the map's 15-cycle, concentration, amplitude, density, Mach and agreement gates, plus consistent half-record lift frequencies and amplitudes. This is a capability screen, not the 30-cycle, three-grid production-quality pilot. `python -m pilot.control report OUT` reproduces the statistics.

For direct comparison at both widths, a second, fixed **(70,170]D/U** window was specified before the wider cylinder reached 70D/U. The same spectral, amplitude and 15-cycle gates apply. Validate stationarity *within* that fixed window: use lift zero-upcrossings, require periods within 20% of the literature period, then apply the usual absolute 0.01 + relative 2% tolerance to Cd, Cl RMS and three probe RMS values over every complete nonoverlapping group of three periods (64 phase points/cycle). This avoids selecting a convenient end window or mistaking partial periods for amplitude drift. It does not replace an out-of-tolerance St with a passing result.

**Is the collision excessively viscous?** A linear shear mode isolates molecular viscosity from curved boundaries, forcing and an outlet. `python -m pilot.control viscosity` fits log amplitude against time in a periodic-x, free-slip-y channel; ν_eff = −slope/k². At both Re, the 32-cell mode is within 1% of the prescribed ν. At eight cells both operators damp more strongly than continuum theory. This test alone cannot validate wake dynamics or curved-wall stresses.

| Re_D | prescribed ν | reg ν_eff, 32 cells | BGK ν_eff, 32 cells | reg ν_eff, 8 cells | BGK ν_eff, 8 cells |
|---:|---:|---:|---:|---:|---:|
| 100 | .004 | .004012 | .004012 | .004199 | .004232 |
| 200 | .002 | .002006 | .002016 | .002102 | .002110 |

As a separate confinement control, `python -m pilot.control confined OUT --duration 165 --workers 2` runs the [Schäfer–Turek / FEATFLOW DFG 2D-2 configuration](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark2_re100.html) at Re_D=100 for both collisions: 22D × 4.1D scored domain, centre (2D,2D), D=20 cells, two stationary no-slip walls. Parabolic inflow and sponge target `u/Umean=6(y/h)(1−y/h)`; Re, St and forces use **bulk** Ulat=0.020, not the 0.030 centreline speed. FEATFLOW level 6, step 1/200: St=0.30188, drag midrange 3.1884 (min/max 3.1569/3.2200), lift min/max −1.0206/+0.9859. Lift extrema are **not** an RMS reference. This is DFG-*like*: the v3 external sponges and Guo pressure boundary are retained instead of the benchmark's natural outlet, and the half-way curved surface is stair-stepped. This secondary case does not override a failed low-blockage control.

**Uniform-inflow cylinder evidence.** Signed errors below are `100 × (computed/reference − 1)` relative to the same Re_D in Qu et al. For each row the lift and all three probes give the same St to the reported precision. The common fixed holdout makes the domain-width comparison like-for-like.

| blockage | Re_D | collision | St (error) | mean Cd (error) | Cl fluct. RMS (error) | cycles in fixed window | frequency gate |
|---:|---:|---|---:|---:|---:|---:|---|
| 10% | 100 | regularized | .17581 (+6.62%) | 1.5621 (+18.61%) | .2596 (+16.71%) | 17.5 | fail |
| 10% | 100 | BGK | .17694 (+7.30%) | 1.5431 (+17.17%) | .2559 (+15.04%) | 17.7 | fail |
| 10% | 200 | regularized | .20177 (+3.05%) | 1.5728 (+19.51%) | .5518 (+17.96%) | 20.1 | pass |
| 10% | 200 | BGK | .20506 (+4.73%) | 1.5270 (+16.04%) | .5430 (+16.08%) | 20.5 | pass |
| 6.67% | 100 | regularized | .17425 (+5.67%) | 1.5438 (+17.22%) | .2587 (+16.30%) | 17.4 | fail |
| 6.67% | 200 | regularized | .20045 (+2.37%) | 1.5584 (+18.42%) | .5451 (+16.53%) | 20.0 | pass |

The wider regularized runs pass the **shedding** checks at both Reynolds numbers: respective P1/P2/P3 RMS(v)/U are `.216/.320/.502` and `.439/.619/.686`. Minimum three-bin power fraction across the four narrowband signals is .983 and .976; half-window lift St is `.17382/.17382` and `.20044/.20044`. Recorded density stays in [.9987,1.0008], max Mach <.056. The separately selected forward windows return St .17426 (only 10.4 cycles after confirmation) and .20025 (17.6 cycles). At 10% blockage the forward regularized records have 18.1 and 25.4 cycles and yield .17602 and .20174. These agree with the fixed-window interpretation.

The Re=100 frequency decision is marginal but not a missing signal: .17425 is 4.97% above the upper end .166 of the literature band, **5.67% above the selected Table 3 value .1649**. We retain the selected reference. Widening the channel moves St toward the unconfined reference, but the drag and fluctuating lift remain high; with only two widths, one D resolution and one streamwise length we cannot separate finite domain, staircase-wall and collision errors. BGK on the identical 10% mesh also misses at Re=100. Neither the paired wakes nor the shear-wave measurement support gross over-dissipation unique to regularization. They do not establish grid convergence or validate the vehicle geometry.

| DFG-like Re_D=100 | settled window D/U | St lift / all probes (error vs .30188) | mean Cd [min,max] | Cl fluct. RMS [min,max Cl] |
|---|---:|---:|---:|---:|
| regularized | (76,165] | .28872 (−4.36%) | 3.1465 [3.1205,3.1746] | .5789 [−.8338,+.8063] |
| BGK | (74,165] | .29059 (−3.74%) | 3.0914 [3.0659,3.1188] | .5727 [−.8261,+.7982] |

Both confined cases pass the requested ±5% **frequency-only** comparison, in the opposite direction from the slip-channel bias. Neither reproduces the reference lift extrema (−1.0206,+.9859). The computation covered six low-blockage and two confined cases on one 16-core ARM host, with at most eight single-thread workers in flight and about 51 minutes elapsed, including the viscosity checks. No AWS work was submitted. The default moving-road solver ID and production dataset interface are unchanged: a 500-step Re_L=600, r=1.5, G=.25 m, 25° comparison (ramp=.1H/U) against `04937ef` reproduced populations, the entire force history and both accumulated face fluxes bit for bit.

**Decision: hold the vehicle pilot.** The regularized solver *can* shed, but its 20-cell low-blockage control does not pass both required Reynolds numbers and its force bias is material. Consequently the conditional high-clearance/tall-vehicle screen was not run. The original vehicle screen has 0/30 robust cases; there is no measured ≥80% vehicle range, no justified Re-to-speed mapping and no evidence to add LES. Next compare D=20/40/80 with a curved/interpolated wall, independently expand upstream/downstream extents and reduce blockage toward 5% and 2.5%. An independent GPU cross-check with [XLB](https://github.com/Autodesk/XLB) (JAX or a supported GPU backend) is an alternative, **not** a verified fix: match the bulk/free-stream normalization and 2-D benchmark BCs, validate St at both Re, converge mean Cd and Cl RMS against Qu, and reproduce the confined force ranges. Only then retest the matched vehicle square-back (already the 0° geometry) versus 25° slant, G=.25/.40 m, baseline versus ≤12% blockage, Re_L=600/1500; require four-signal agreement and medium/fine consistency before claiming a production range. A new engine needs its own solver ID, conservation and acoustic checks, and a separate full pilot.
