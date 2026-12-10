# Pre-registered qualification (no production approval)

Use physical obstacle diameter and approach speed for cylinders, and mean speed for DFG. Compare each collision separately. At D=80 and 2.5% blockage both Reynolds numbers must meet relative errors of 2% for St, 3% for mean Cd and 5% for fluctuating Cl RMS. Qu et al. (2013), Table 3: (0.1649,1.317,0.2224) at Re=100 and (0.1958,1.316,0.4678) at Re=200. Report D=40 versus D=80 at *fixed* blockage, and both blockages at fixed resolution. Two grids measure a change, not an order of accuracy. Historical experimental St is about 0.16–0.17 at Re=100; near Re=200 experimental mode transitions mean a 2-D calculation is not a 3-D validation.

DFG 2D-2: St=0.30188 within 1%; each extremum of Cd [3.1569,3.2200] and Cl [-1.0206,0.9859] within 2% of its reference magnitude. Do not accept transient fits, short traces or nonfinite values. Compare periodic shear decay to the molecular viscosity and measure isolated acoustic returns separately at each end. CPU smoke tests never qualify either collision. Do not select a collision, publish a shedding domain, or use scenario outputs as truth before checking the full measurements.

Independent comparison bands used by the existing audit: Re=100 St=0.164–0.166; Re=200 St=0.19–0.20. See [Qu et al.](https://doi.org/10.1016/j.jfluidstructs.2013.02.007), [Williamson](https://doi.org/10.1146/annurev.fl.28.010196.002401), and [Henderson](https://doi.org/10.1063/1.868459).

## CPU-only results (not qualification)

Python 3.12, ARM64 JAX CPU. BGK, D=10, 120 × 50 including pads, Re=100, U=0.02, no ramp: 300 timed steps after compilation in 0.276 ms/step, final density range 0.99854–1.00187. This measures stability only. Periodic shear, viscosity target 0.02: measured BGK 0.0200624 and KBC 0.0200539. At the 192 × 72 core pulse configuration, BGK characteristic return amplitude divided by incident amplitude at the same probe was 0.9373 inlet / 0.8765 outlet without pads; 0.00292 inlet / 0.00267 outlet with two body heights of padding at both ends. The acoustic test does not establish vehicle shedding. No GPU timings or cylinder/DFG qualification data yet.
