# Experiment interface v2 (shared contract)

All experiment code (CFD v2, evaluator, NN baselines, cheap baselines, AutoSim adapter) follows this file.
Change it only with a version bump. Plan: `docs/experiment-plan.md`.

## 1. Dataset files

One `.npz` per split, written by `sim/cfd/assemble_v2.py`. Split names:
`train_pool`, `val`, `test_id`, `test_ood_slant`, `test_ood_speed`.

| key | shape | dtype | meaning |
|---|---|---|---|
| `velocity_x`, `velocity_y` | `[n, T, ny, nx]` | float32 | m/s, x right, y up, array order (time, y, x) |
| `pressure` | `[n, T, ny, nx]` | float32 | Pa-like gauge pressure `rho_air * cs2_phys * (rho_lat - 1)`, `rho_air = 1.2 kg/m3`; 0 inside solids |
| `solid_mask` | `[n, ny, nx]` | float32 | 1 inside the vehicle, 0 fluid |
| `inflow_speed`, `slant_angle`, `ground_clearance`, `reynolds_number` | `[n]` | float64 | m/s, deg, m, 1 |
| `dt` | `[n]` | float64 | seconds between saved frames |
| `condition_id` | `[n]` | int64 | unique id across all splits |
| `flow_class` | `[n]` | `<U10` | `steady`, `weak`, `periodic`, `multimode` (from the reference generator) |

Not in any file given to a method: force histories (`cd`, `cl`), whole-trajectory statistics.
Forces live in a separate `forces_<split>.npz` used only by the scorer for the drag proxy check.

Defaults (subject to the stage 0a pilot): `ny, nx = 96, 256`, `T = 160`, cell size `0.025 m`.
Values of velocity and pressure inside solid cells are 0.

## 2. Windows

- Input: 4 consecutive frames. Rollout length for scoring: `H = 64`.
- Training windows: any start `s` with `s + 4 + k <= T` (method decides `k`); stride 4 is the default.
- Scoring windows: per condition, 4 starts `s in {0, 24, 48, 72}` (fixed; `72 + 4 + 64 = 140 <= 160`).
  A scoring window is identified by `(condition_id, start)`.

## 3. Method input (what any predictor may see at inference)

```python
inputs = {
    "frames": float32[4, ny, nx, 3],   # channels: velocity_x, velocity_y, pressure
    "solid_mask": float32[ny, nx],
    "scalars": float64[4],             # inflow_speed, slant_angle, ground_clearance, reynolds_number
    "dt": float,
}
# returns float32[H, ny, nx, 2]  (velocity_x, velocity_y)
```

AutoSim programs keep AutoSim's own signature `rollout(initial_window, scalars, dt, n_steps, static_fields)`;
`exp/adapters/autosim.py` maps between the two.

## 4. Prediction files (what a method hands to the scorer)

`predictions/<method>/<run_label>/<split>.npz`:

| key | shape | dtype |
|---|---|---|
| `pred` | `[W, 64, ny, nx, 2]` | float16 |
| `condition_id` | `[W]` | int64 |
| `start` | `[W]` | int64 |
| `meta_json` | `()` | str: method, run label, seed, versions, timing summary |

`W` must equal the number of scoring windows of the split, in the scorer's canonical order
(sorted by `condition_id`, then `start`). Non-finite values are allowed and count as failures.

## 5. Scorer

`exp/eval/score.py --truth <split>.npz --pred <pred.npz> --out <metrics.json>` computes every metric of
plan §5 per window, then per condition (mean over its 4 starts), and writes both. It never imports method code.

## 6. Baselines for the XLB vehicle-window experiment

`scripts/exp_jobs.py baseline EXP --method hybrid --train-size 38 --seed 0 --label hybrid-38-s0 --split val`
submits the CPU hybrid. `analog`, `pod`, and `hybrid` support the same `--train-size` argument.
For a sized job the submitter sets `TRAIN_SIZE` and `ORDER_URI` (the `data/condition_order.json` S3 object).
Locally use `--train-size N` and optionally `--order PATH`; the default order file is next to the training NPZ.
The order is the seed-0 NumPy permutation of sorted condition IDs used by the NN; baselines take the JSON
prefix, as AutoSim does. Omitting the size uses every trajectory in original archive order and needs no JSON.
`meta_json.train_size` and `train_condition_ids` identify the effective training data.

`TOOL=hybrid` needs `TRAIN_URI`, `VAL_URI`, `INPUT_URI` and `OUT_URI`; `SEED` and `RUN_LABEL` are optional.
The image installs the pinned `hybrid` dependency extra. The residual CNN does not feed velocities back into
LBM. Each of three epochs uses all 39 stride-four starts per v1 condition, updates once per window in seeded
random order, and selects the epoch on all canonical validation windows. Longer records are deterministically
capped at 39 distinct starts per condition per epoch (without replacement). The `training` object
records epochs, updates, sampling budget, update/validation seconds and total fit seconds (excluding staging
and final predictions). At N=384 this gives 44,928 updates.

The 128×48 restart uses 0.05 m cells, rows increasing away from the moving road, in the observed 6.4×2.4 m
window. Fluid-weighted 2×2 restriction excludes solid zeros; a tie in the coarse body mask is solid. The
regularized D2Q9 solver sets the road speed immediately, and bounces populations back at the coarse body.
The observed left and upper cuts are not physical wind-tunnel walls: they are held at the final observed
equilibrium profile (including normal velocity). Outflow extrapolates velocity/nonequilibrium at the last
observed pressure. This is a closure for missing exterior data, not a reconstruction of the 5 m tunnel.
With `s = U/0.02`, lattice densities are `1 + p/(0.4 s²)`, molecular viscosity is `0.02 × 1.8/(dx × Re_L)`
and lattice steps per saved frame are `dt × s/dx` (150 at the v1 cadence). The equilibrium restart uses the
last frame; the nonequilibrium restart additionally projects a four-frame equilibrium derivative onto stress.

## 7. AutoSim search objective (E6 variant)

`OBJECTIVE=main` (default) ranks candidates by `valMainVrmse`. `OBJECTIVE=e6` (`exp_jobs.py search --objective e6`) ranks by `valE6`, computed on validation windows only (`exp_autosim/metric.py:e6`):

```
valE6 = main + 1.0 * wake + 0.25 * min(3, |log10 K|)
```

- `main`: fluid-cell velocity vRMSE, mean of steps 33–64 (as `valMainVrmse`).
- `wake`: the same vRMSE restricted to fluid cells downstream of the body's rear end.
- `K`: predicted ÷ true wake fluctuation kinetic energy over steps 1–64 (per-cell time variance of u and v, time mean removed, averaged over wake cells).
- Weights: the wake term has the same units as `main`, so weight 1. A factor-2 error in K costs 0.075, comparable to the main metric of a good stage-1 program (0.03–0.2). The cap of 3 decades keeps a frozen forecast (K ≈ 0) at 0.75 instead of a value set by the floor.

The objective is recorded as `objective` in `job-manifest.json`.

## 8. E5 timing

See [the timing protocol, submission commands and JSON schema](timing.md).
