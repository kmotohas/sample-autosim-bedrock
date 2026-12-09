# Wake forecast evaluation

From this directory, run `uv sync --frozen` and `uv run pytest -q`.
Create a smoke split with `uv run python -m synthetic /path/to/fixtures`.
As the trusted dataset preparer, run `uv run python -m make_inputs --truth test_id.npz`. Only give the resulting `test_id_inputs.npz` to predictors; keep the truth and forces in the scoring environment. Archives contain `frames[W,4,y,x,3]`, `solid_mask[W,y,x]`, `scalars[W,4]`, `dt[W]`, `condition_id[W]`, `start[W]`, ordered by condition ID then start. Neural export expects the same inputs file in its `--data-dir`.
Run `uv run python -m baselines.run pod --train train_pool.npz --val val.npz --input test_id_inputs.npz`.
Use `analog` (no validation required) or `persistence` (no training required) instead of `pod`.
Then run `uv run python eval/score.py --truth test_id.npz --pred predictions/pod/default/test_id.npz --out scores.json`.
Optional `--forces forces_test_id.npz` validates the reference momentum deficit against Cd.
Archives are expanded into temporary mmap backing files: reserve disk space for uncompressed inputs and output. Use a training subset archive for smaller training budgets.

## Physical baselines

`uv run python -m baselines.coarse_lbm --variant neq --input test_id_inputs.npz --out predictions/coarse_lbm_neq/default/test_id.npz` restarts at half resolution. The equilibrium variant is `eq`. Both use the same physical parameters, cell-centred bilinear prolongation, and linear interpolation between surrounding lattice times (no accumulation of rounded saved-frame intervals). The neq variant projects a finite difference of equilibrium populations along each lattice direction onto the second moments. The four-frame backward derivative is in lattice units. No reference continuation is available to either predictor.

`uv run --extra hybrid python -m baselines.hybrid --train train_pool.npz --val val.npz --input test_id_inputs.npz --out predictions/hybrid/default/test_id.npz --seed 0` trains a 12-channel CNN on one-step residuals and selects the epoch with lowest ranked validation main metric. Each saved frame gets a velocity correction; the correction does not feed back into the coarse populations. `--device cuda` moves the CNN, not the NumPy LBM, to GPU.

Restart sanity case: 10 m/s, slant 25 degrees, clearance 0.15 m, Re 500. After 16 fine lattice steps (fine resolution 1), restart at resolution 0.5; compare against steps 17–20 of the uninterrupted fine trajectory. Fluid-only RMSE over both velocity components (m/s): equilibrium **0.558, 0.701, 0.718, 0.729**; regularized **0.544, 0.668, 0.704, 0.726**. This measures restart **plus** coarsening/prolongation in an early transient, not production accuracy. Production reports include the first four saved-step vRMSE against their own fine reference.

## Reports and container jobs

Store scorer outputs as `SIZE/METHOD/RUN/SPLIT/metrics.json` below one root. `uv run python -m report --root metrics --out results` writes Markdown, JSON and seven PNGs. H1 uses size 38; H2 and H3 use size 384 and select one NN by validation main score (ties use the declared network order). H3 requires superiority on **both** OOD splits, using the larger one-sided p-value. Confirmatory accuracy hypotheses require three repeats. No Holm claim is made when the four-hypothesis family is incomplete. Plots are descriptive; missing or nonfinite diagnostics are not replaced by zero.

For H4, qualifying CPU/GPU timing metadata give a descriptive test of the time threshold. Alternatively `--timing benchmark.json` accepts an independently measured object with `batch_size:1`, `steps:64`, `repetitions:20`, `cpu_threads:8`, `gpu_count:1`, `hardware` (name both devices), `nn_gpu_median_s`, `autosim_cpu_median_s`. Supply `condition_timings` with two condition-ID-to-median-seconds maps (`nn_gpu`, `autosim_cpu`) to bootstrap the ratio of medians using 10,000 paired condition draws. The headline medians must correspond to those maps. Alternatively supply `p_one_sided` and `pvalue_source` if an independently justified timing test exists. Never infer a timing p-value from the two headline medians alone. CI uncertainty covers condition resampling, not retraining variation; run means are separate.

The ARM64 experiment-tools image uses the repository root as build context. `OUT_URI` is a full S3 object URI except for `report`, where it is an output prefix. Only the trusted preparer and scorer need access to truth. Restrict each job role to its input and output prefixes.

|TOOL|Required source URI environment variables|Options|
|---|---|---|
|make_inputs|TRUTH_URI|—|
|baseline|INPUT_URI; TRAIN_URI for analog/pod; VAL_URI for pod|METHOD (required), RUN_LABEL, SEED|
|coarse_lbm|INPUT_URI|VARIANT (eq/neq), RUN_LABEL|
|score|TRUTH_URI, PRED_URI|FORCES_URI|
|report|METRICS_URI (prefix)|TIMING_URI|

## Definitions not fixed numerically by the plan

- The range is per-reference-trajectory, per-field, fluid min/max plus one range on either side (paper C.1). One bad fluid value fails its step. Main/short use a reserved worst score of 1e9 at each failed step, never drop a window, and reject valid scores exceeding the reserve. Raw and clipped diagnostics are separate; undefined values are JSON null. Divergence rate counts windows with at least one failed step.
- Spatial Pearson is computed per field, then averaged. Equal constant fields match; a constant unequal field has correlation zero. Temporal change is the mean absolute step difference over fluid cells and both components. Full and last-quarter statistics subtract separate per-cell means. Ratios floor each operand at 1e-30 in physical units.
- Probe stations lie 0.5, 1 and 2 mask-derived body heights downstream, bilinearly interpolated at body mid-height. Profiles use both mean velocity components at those sections. Absolute Strouhal error uses median peak St of detected probes only; null means no resolved peak, not zero error. Hann-window AC peaks need at least 25% of spectral power and RMS at least 0.01 U in two of three probes. Count reference weak, periodic and multimode as shedding; also retain condition IDs to allow stratification.
- The pressure-inclusive proxy integrates streamwise momentum deficit minus gauge pressure one height downstream, normalizing by ρU²H/2. Vertical velocity has no streamwise flux through this plane. Interface-v2 methods do not return forecast pressure: no predicted pressure-inclusive proxy or drag claim is possible. Reference Cd validation returns trajectory mean pairs, biases and RMSE, not an automatic acceptance threshold.
- Analog minimizes mean standardized four-frame channel MSE over mutually fluid cells plus mean standardized scalar squared distance. POD uses a seeded Gaussian covariance sketch, exact reduced SVD, four latent lags and normalized scalars; validation chooses minimum ranked main score over a rank/ridge grid. Standardization and POD fit only training trajectories. The timing metadata measures end-to-end prediction and writing to the output array, not the separate formal H4 benchmark.
- `eval.stats.repetitions` returns every run and its condition median; compare ID-keyed median mappings with `h1`, `h2`, `h3`. Bootstrap uses paired condition draws, percentile 95% limits and centered one-sided bootstrap p-values; H1 uses the maximum of its four p-values. Select the H2/H3 NN on validation before testing. `holm` takes the complete family including an externally supplied H4 timing p-value; H1–H3 alone do not establish four-hypothesis significance. `rankings` returns descriptive Friedman statistics, average ranks and the Nemenyi critical difference.
