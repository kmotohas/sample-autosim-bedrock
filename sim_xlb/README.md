# XLB candidate reference — diagnostic use only

XLB 0.3.2 provides the JAX D2Q9 equilibrium, collision and pull stream. XLB imports Warp even on JAX, hence the `warp` extra. The lock selects JAX 0.8.2 with the CUDA 12 plugin on Linux amd64 (not XLB's CUDA 13 extra). Target: driver 550+, T4/A10G/L4; GPU compatibility, memory use, throughput and physics qualification have **not** been measured. Docker build context is repository root. No regularized collision is exposed by this XLB release; a regularized *boundary* is not a collision.

## Discretization

- Cell-centred grid in metres, FP32 populations/equilibrium/collision, FP64 summed forces and mass. Vehicle uses 1.8 m for viscosity, 0.6 m for force coefficients and Strouhal. Cylinder/DFG use diameter for all three; DFG uses bulk (not maximum) inlet velocity. Two stationary no-slip channel walls for DFG, two free-slip walls for the unconfined approximation, moving floor/no-slip and specular ceiling for the vehicle. DFG has no external sponge and keeps the 2.2 × 0.41 m domain.
- Non-equilibrium extrapolation imposes inlet velocity and outlet density. At inlet/outlet corners use equilibrium only. Quadratic relaxation pads lie outside the sampled domain. Startup follows a raised cosine over five obstacle height transit times. The multiply constrained vehicle outline is a signed implicit surface, **not** an exact Euclidean distance to an ellipse. Links are intersected by bisection on its analytic zero contour. Bouzidi reconstruction interpolates the reflected population using the fractional link intersection. Force sums `(outgoing + actual_returned) * direction` over cut links, not `2 * outgoing` unless justified by the wall rule. Interpolated links do not guarantee exact global mass conservation; inspect control-volume balance on body runs.
- Native fluid centres each represent one cell volume. The 256 × 96 interface takes an arithmetic mean over native fluid cells in each aligned block; native solid centres do not dilute the mean. Coarse vehicle centres inside the analytic body are masked and zeroed. A coarse fluid centre with no native fluid is an error. This is voxel-volume weighting, not exact cut-cell quadrature. `dx`, probes, profiles and integrated fluxes remain native private diagnostics.
- No collision selected. Compare both against `VALIDATION.md`. Confirm sustained stationarity, force/signal quality, physical Mach number, density variation, budgets, blockage dependence and runtime on target hardware before considering production. The CPU suite tests periodic mass conservation, not an exact mass balance at a curved obstacle.

## Running the arrays

On a configured GPU worker, from repository root after `uv sync --project sim_xlb --extra gpu --frozen`:

```sh
JAX_PLATFORMS=cuda uv run --project sim_xlb --frozen --extra gpu python -m sim_xlb.validate --index "$AWS_BATCH_JOB_ARRAY_INDEX" --out "$OUT/validate"
JAX_PLATFORMS=cuda COLLISION="$COLLISION" uv run --project sim_xlb --frozen --extra gpu python -m sim_xlb.map --index "$AWS_BATCH_JOB_ARRAY_INDEX" --out "$OUT/map"
JAX_PLATFORMS=cuda uv run --project sim_xlb --frozen --extra gpu python -m sim_xlb.run_scenario --diagnostic-only --collision "$COLLISION" --split "$SPLIT" --index "$AWS_BATCH_JOB_ARRAY_INDEX" --out "$OUT/scenario"
```

`OUT` is a writable output directory. Validation uses **28** independent children (0–13 BGK, 14–27 KBC). Within each group: 0–7 cylinder `(Re=100,200; D=40,80; blockage=.05,.025)` in product order, 8 DFG, 9 shear, 10–13 `(inlet,outlet) × (un-padded,padded)`. Map uses **24** children, 0–23, each running medium/fine for the same condition. Set `COLLISION` only after reviewing validation. Run `python -m sim_xlb.report validate "$OUT/validate"` or `python -m sim_xlb.report map "$OUT/map"` from the project environment for CSV. Retain JSON rows for DFG extrema, peak fractions and all probe frequencies. The fine 2.5% cylinder has 2880 × 3200 cells including pads; even the 10-through-time warmup needs 1.28 million steps. Profile a single child before scheduling the sweep; a CPU smoke timing does not predict GPU wall time.

In an existing GPU Batch job definition using this image, keep its default entrypoint. Set `MODE=validate|map|scenario`, `DATA_BUCKET`, `RUN_ID` and array size as above. For map and scenario also supply `COLLISION`; for scenario supply `SPLIT` and `DIAGNOSTIC_ONLY=1`. Scenario array size is the split cardinality (384/32/64/32/32 respectively). Use distinct run IDs for different collision choices. Successful files go to `s3://$DATA_BUCKET/runs/$RUN_ID/scenarios/$MODE/`. No resources are provisioned by this package.

The cylinder domain study is a **separate** 25-child validation array on the updated image: keep the default entrypoint, set `MODE=validate`, `VALIDATE_INDEX_OFFSET=28`, and a fresh `RUN_ID` plus `DATA_BUCKET`. Batch children 0–24 then write absolute case IDs **28–52**. An explicit CLI `--index` is always absolute and ignores the offset. `python -m sim_xlb.report domain "$OUT/validate"` reads only these 25 rows; `report validate` still reads only the original 28. See the validation note for the matrix, estimated GPU time, and interpretation.

## Integration boundary

The shared assembler **explicitly rejects** any solver other than the NumPy solver and any smoke or nonstationary records. Correctly shaped files with the genuine XLB ID therefore cannot be assembled by its current CLI. Do not spoof the ID, swap modules, or disable stationarity. Proposed upstream change: accept an explicitly selected solver ID, validate every child against it and write it to the split's ZIP comment; retain the NumPy default and other gates. Until then, use XLB files only as private diagnostic outputs.
