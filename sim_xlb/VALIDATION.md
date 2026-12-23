# Pre-registered qualification (no production approval)

Use physical obstacle diameter and approach speed for cylinders, and mean speed for DFG. Compare each collision separately. At D=80 and 2.5% blockage both Reynolds numbers must meet relative errors of 2% for St, 3% for mean Cd and 5% for fluctuating Cl RMS. Qu et al. (2013), Table 3: (0.1649,1.317,0.2224) at Re=100 and (0.1958,1.316,0.4678) at Re=200. Report D=40 versus D=80 at *fixed* blockage, and both blockages at fixed resolution. Two grids measure a change, not an order of accuracy. Historical experimental St is about 0.16–0.17 at Re=100; near Re=200 experimental mode transitions mean a 2-D calculation is not a 3-D validation.

DFG 2D-2: St=0.30188 within 1%; each extremum of Cd [3.1569,3.2200] and Cl [-1.0206,0.9859] within 2% of its reference magnitude. Do not accept transient fits, short traces or nonfinite values. Compare periodic shear decay to the molecular viscosity and measure isolated acoustic returns separately at each end. CPU smoke tests never qualify either collision. Do not select a collision, publish a shedding domain, or use scenario outputs as truth before checking the full measurements.

Independent comparison bands used by the existing audit: Re=100 St=0.164–0.166; Re=200 St=0.19–0.20. See [Qu et al.](https://doi.org/10.1016/j.jfluidstructs.2013.02.007), [Williamson](https://doi.org/10.1146/annurev.fl.28.010196.002401), and [Henderson](https://doi.org/10.1063/1.868459).

## CPU-only results (not qualification)

Python 3.12, ARM64 JAX CPU. BGK, D=10, 120 × 50 including pads, Re=100, U=0.02, no ramp: 300 timed steps after compilation in 0.276 ms/step, final density range 0.99854–1.00187. This measures stability only. Periodic shear, viscosity target 0.02: measured BGK 0.0200624 and KBC 0.0200539. At the 192 × 72 core pulse configuration, BGK characteristic return amplitude divided by incident amplitude at the same probe was 0.9373 inlet / 0.8765 outlet without pads; 0.00292 inlet / 0.00267 outlet with two body heights of padding at both ends. The acoustic test does not establish vehicle shedding. No GPU timings or cylinder/DFG qualification data yet.

## CPU/CUDA control discrepancy

Indices 9 and 11 use the same code and settings on CPU and CUDA. Index 9 has an 8 × 32 periodic lattice, viscosity 0.02, a 20-step transient and a 400-step fit; no wall, pad, or boundary scatter participates. Index 11 is `('inlet', True)`: 192 × 72 core, 36 extra cells at **each** end, no ramp, probe at column 72. Pad coefficients and probe indices are calculated on the host. Both controls store FP32 populations; enabling x64 permits FP64 diagnostics but does not require FP32 accuracy inside matrix products. XLB's single-GPU message is hardware detection, not a distinct boundary implementation.

The original compiled momentum and equilibrium dot products both requested `[DEFAULT, DEFAULT]` operand precision. Tiny net momentum is a difference of much larger populations. As a sensitivity experiment, rounding **only** the population operand of the momentum contraction to 10 fraction bits (`jax.lax.reduce_precision`, exponent bits 8) on CPU gave viscosity 0.022590, padded inlet 0.6816 and padded outlet 0.6570. That is evidence that precision loss can break both controls, **not** a reproduction of the reported GPU values or their inlet/outlet asymmetry. The previous GPU artifacts do not identify the actual accelerator or selected math kernel. The fix requests `[HIGHEST, HIGHEST]` for the solver and XLB contractions; it changes neither the sponge nor the lattice storage dtype. A compiled-IR regression checks the request, independent of whether the CPU honors `DEFAULT` at full precision.

With the fix the full CPU CLI gives index 9 viscosity 0.0200623862 and index 11 return/incident 0.0029184852 (incident 0.0011383880, returned 0.0000033224), unchanged from the original CPU CLI. The reduced regression uses 4 × 32 for shear (same wavelength and fit) and a 128 × 48 pulse core (24 pad cells at each end). The padded-pulse return/incident < 0.02 is a **new numerical regression guard**, not a retroactive cylinder qualification criterion or a gate on bare boundaries.

To test causality without rebuilding, use the original image and repeat only indices 9 and 11 with `JAX_DEFAULT_MATMUL_PRECISION=highest`, against the original default on the **same GPU model**, keeping the image digest, driver and remaining environment fixed. Record the actual device for each child; T4 does not support TF32. Use a fresh run ID and do not pool either validation set with the other. If the discrepancy persists, compare the incident and returned amplitudes separately on the instrumented build before changing sponge physics. Existing GPU cylinder/DFG outputs remain provisional.

## Cylinder domain study: evidence and decision

With highest-precision contractions, the reported DFG, shear and pulse controls pass, but the unconfined-cylinder candidates remain biased high. Example: on L40S at Re=100, D=40 cells, 2.5% blockage, BGK gives (St, mean Cd, fluctuating Cl RMS) = (0.17015, 1.39295, 0.25013); KBC gives (0.17002, 1.39030, 0.24893). These two collisions agree much more closely with each other than with Qu. Lift and three probe frequencies agree within 0.00001 for both. The available grid and blockage comparisons do **not** establish domain independence: they changed neither streamwise distance nor boundary type. Agreement on frequency does not validate the force magnitude.

Distances below are from the cylinder **centre**, in diameters; H is full lateral width. All coefficient triples are (St, mean **total** Cd, fluctuating Cl RMS), not pressure drag, peak lift, or peak-to-peak lift.

| Study | Re | Upstream / downstream / H | Coefficients | Boundary conditions |
|---|---:|---|---|---|
| [Qu et al. (2013)](https://doi.org/10.1016/j.jfluidstructs.2013.02.007), §2 and Table 3 | 100 | 60 / 60 / 120 | 0.1649, 1.317, 0.2224 | Centred square; uniform inflow, prescribed lateral freestream, convective outlet |
| Qu et al., Table 3 | 200 | 50 / 50 / 100 | 0.1958, 1.316, 0.4678 | Same |
| [Park, Kwon & Choi (1998)](https://doi.org/10.1007/BF02942594) | 100 | 50 / 20 / 100 (diameter of polar part) | 0.165, 1.33, 0.235 | C-grid; far-field Dirichlet, convective outlet. Study ends at Re=160, not a Re=200 reference. |
| [Posdziech & Grundmann (2007)](https://doi.org/10.1016/j.jfluidstructs.2006.09.004) | 100 | 70 / 50 / 140 for this comparison | 0.1644, 1.325, 0.228 | Spectral rectangular domain, lateral freestream, outlet velocity Neumann and zero pressure. Their domain sweep kept Xd=50 and varied Xu and H/2 from 20 to 4000. |

Park and Posdziech–Grundmann comparison values and geometries are transcribed from [Qu's archived manuscript](https://publications.lib.chalmers.se/records/fulltext/180053/local_180053.pdf), Table 1 and §3.2, **not** assumed to be infinite-domain limits. Qu's own Table 2 at fixed time step 0.02 reports (0.1660, 1.326, 0.2191) at H=60 versus (0.1647, 1.310, 0.2151) at H=200: making the square larger shifts all three down, but changes several boundary distances together. Posdziech–Grundmann found forces more sensitive to extent than St. Park obtained St=0.165 with only 20D downstream but 50D upstream. These are reasons to isolate upstream distance, not proof that the inlet causes our bias. Qu §3.1 uses lift FFT, fluctuation standard deviation and total pressure-plus-friction drag. XLB uses lift FFT in D/U time units, lift standard deviation, and full momentum exchange divided by ½ρU²D per unit span; there is no evident factor-of-two or RMS/peak convention mismatch.

**Gate recommendation:** retain and report the existing D=80/2.5% gate against Qu for the far-field claim. Do not substitute Park, adjust tolerance, or mark a D=40 diagnostic as a pass. For a separate claim about the finite slip tunnel, prospectively register an independent solver reference matched in Xu, Xd, H, all BCs and normalization. Report that result alongside, not instead of, the original gate. If the extent sweep trends toward Qu, repeat the selected geometry at D=80 and increase width toward Qu's before claiming far-field convergence. If not, investigate lateral and outlet BCs and independently cross-check momentum-exchange drag against a control-volume balance.

## New indices and L40S budget

Indices 28–51 are D=40, H=40D (2.5% blockage), slip laterals and unchanged U_lattice=0.02. Add two sponge diameters **outside each core end**; inlet/outlet are Xu+2 and Xd+2 from the centre. Only the distances to the sponge interfaces change. For each six-child block the table gives offsets. Block starts: 28 BGK/Re100, 34 BGK/Re200, 40 KBC/Re100, 46 KBC/Re200. Index 52 repeats index 40 with prescribed free-stream velocity (U,0) on both lateral faces via moving halfway bounce-back. This cheap paired control changes neither grid size nor relaxation pads; it is not a replica of Qu's much wider domain. Compare 8/24 against historical 1, 5, 15, 19 respectively; historical child 5 reports **Tesla T4**, not L40S.

| Offset | Xu / Xd | Padded grid, nx × ny | Estimated minutes on one L40S, D=40 |
|---:|---:|---:|---:|
| 0 | 8 / 24 | 1440 × 1600 | 50 |
| 1 | 8 / 48 | 2400 × 1600 | 104 |
| 2 | 16 / 24 | 1760 × 1600 | 66 |
| 3 | 16 / 48 | 2720 × 1600 | 125–126 |
| 4 | 32 / 24 | 2400 × 1600 | 104 |
| 5 | 32 / 48 | 3360 × 1600 | 173–175 |

**Basis, not measured runtimes:** original L40S rows 1/15 (Re100) and 19 (Re200) record warmup 640,000 and 3,001 measured samples. With stride 400 and 339/225 stationarity samples, total steps are 1,976,000/1,930,400. The original rows lack elapsed time. The output timestamps of short control 9 and case 1 are ~50 minutes apart; control 23 and cases 15/19 are ~50/~47 minutes apart. If each cohort started together and transfer delays were comparable, these support a rough 50-minute planning baseline (~1.5 billion padded-site updates/s), **not** Batch execution durations. Confirm from Batch startedAt/stoppedAt if needed. For length L=Xu+Xd, extrapolate `40*(L+4)*1600 * [20000*L + 400*(3001+stationarity_samples)]` site updates at constant effective LUPS. Index 52 also budgets ~50 min; the 25 children total roughly 42 single-L40S GPU-hours, not queue wall time. Actual stationarity, GPU model, compilation and memory bandwidth can change these estimates. New rows record trace elapsed seconds (including initialization/JIT and diagnostics, excluding queue/upload), actual steps, and effective LUPS.
