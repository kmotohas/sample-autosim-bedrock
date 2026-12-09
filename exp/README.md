# Wake forecast evaluation

From this directory, run `uv sync --frozen` and `uv run pytest -q`.
Create a smoke split with `uv run python -m synthetic /path/to/fixtures`.
Run `uv run python -m baselines.run pod --train train_pool.npz --val val.npz --input test_id.npz`.
Use `analog` (no validation required) or `persistence` (no training required) instead of `pod`.
Then run `uv run python eval/score.py --truth test_id.npz --pred predictions/pod/default/test_id.npz --out scores.json`.
Optional `--forces forces_test_id.npz` validates the reference momentum deficit against Cd.
Archives are expanded into temporary mmap backing files: reserve disk space for uncompressed inputs and output. Use a training subset archive for smaller training budgets.

## Definitions not fixed numerically by the plan

- The range is per-reference-trajectory, per-field, fluid min/max plus one range on either side (paper C.1). One bad fluid value fails its step. Main/short use a reserved worst score of 1e9 at each failed step, never drop a window, and reject valid scores exceeding the reserve. Raw and clipped diagnostics are separate; undefined values are JSON null. Divergence rate counts windows with at least one failed step.
- Spatial Pearson is computed per field, then averaged. Equal constant fields match; a constant unequal field has correlation zero. Temporal change is the mean absolute step difference over fluid cells and both components. Full and last-quarter statistics subtract separate per-cell means. Ratios floor each operand at 1e-30 in physical units.
- Probe stations lie 0.5, 1 and 2 mask-derived body heights downstream, bilinearly interpolated at body mid-height. Profiles use both mean velocity components at those sections. Absolute Strouhal error uses median peak St of detected probes only; null means no resolved peak, not zero error. Hann-window AC peaks need at least 25% of spectral power and RMS at least 0.01 U in two of three probes. Count reference weak, periodic and multimode as shedding; also retain condition IDs to allow stratification.
- The pressure-inclusive proxy integrates streamwise momentum deficit minus gauge pressure one height downstream, normalizing by ρU²H/2. Vertical velocity has no streamwise flux through this plane. Interface-v2 methods do not return forecast pressure: no predicted pressure-inclusive proxy or drag claim is possible. Reference Cd validation returns trajectory mean pairs, biases and RMSE, not an automatic acceptance threshold.
- Analog minimizes mean standardized four-frame channel MSE over mutually fluid cells plus mean standardized scalar squared distance. POD uses a seeded Gaussian covariance sketch, exact reduced SVD, four latent lags and normalized scalars; validation chooses minimum ranked main score over a rank/ridge grid. Standardization and POD fit only training trajectories. The timing metadata measures end-to-end prediction and writing to the output array, not the separate formal H4 benchmark.
- `eval.stats.repetitions` returns every run and its condition median; compare ID-keyed median mappings with `h1`, `h2`, `h3`. Bootstrap uses paired condition draws, percentile 95% limits and centered one-sided bootstrap p-values; H1 uses the maximum of its four p-values. Select the H2/H3 NN on validation before testing. `holm` takes the complete family including an externally supplied H4 timing p-value; H1–H3 alone do not establish four-hypothesis significance. `rankings` returns descriptive Friedman statistics, average ranks and the Nemenyi critical difference.
