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
