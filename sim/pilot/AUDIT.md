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
