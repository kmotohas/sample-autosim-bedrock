# E5: wall time for one 64-step forecast

Use the smallest `(condition_id, start)` in the experiment's **validation inputs** for every method. One call uses one window. The first call (including lazy compilation) is recorded separately. The next 20 calls restart from the same input; report their median and linearly interpolated 95th percentile in seconds. Device calls synchronize before the clock stops. Storage access, initial fitting/loading, and one-time host/device transfers are not warm rollout latency. CPU outputs reside on the host; a zero transfer time denotes no device transfer, not zero storage I/O.

The five baseline implementations and fitted NumPy candidate run with eight CPU threads available. A single GPU job per NN checkpoint measures both CPU (eight threads) and one CUDA GPU. XLB measures one GPU advancing native populations by `64 × stride` lattice steps, without field export or stationarity spin-up. A separate prerequisite job constructs a stationary reference for the same condition/cadence and saves its populations, flux and step counter after the last input frame. Each timed call starts from that immutable state. The dry-run test is not GPU evidence. The Fargate machine label describes the allocation; AWS does not expose the underlying instance SKU to the task.

## Submit after the matching inputs, candidates and checkpoints exist

Run from the repository root in Bash. Set the experiment, reported AutoSim run, checkpoint labels, validation-selected network, and gate-selected upstream distance to the actual values. Use a distinct experiment prefix for a new panel: rerunning a method replaces that method's timing object. Do not combine runs from different experiments.

```bash
: "${EXP:?}" "${AUTOSIM_LABEL:?}" "${UNET_LABEL:?}" "${CONVNEXT_LABEL:?}" "${FNO_LABEL:?}" "${MULTISTEP_LABEL:?}" "${WINNER:?}" "${UPSTREAM_H:?}"
jobs() { uv run --no-project python scripts/exp_jobs.py "$@"; }
ids=()
for method in persistence coarse_lbm; do ids+=("$(jobs timing-cpu "$EXP" --method "$method")"); done
for method in analog pod hybrid; do ids+=("$(jobs timing-cpu "$EXP" --method "$method" --train-size 384 --timeout-hours 24)"); done
ids+=("$(jobs timing-autosim "$EXP" --label "$AUTOSIM_LABEL" --train-size 384 --memory-gib 60)")
ids+=("$(jobs timing-nn "$EXP" --model unet --label "$UNET_LABEL")")
ids+=("$(jobs timing-nn "$EXP" --model convnext --label "$CONVNEXT_LABEL")")
ids+=("$(jobs timing-nn "$EXP" --model fno --label "$FNO_LABEL")")
ids+=("$(jobs timing-nn "$EXP" --model unet_multistep --label "$MULTISTEP_LABEL")")
xlb_jobs=$(jobs timing-xlb "$EXP" --upstream-h "$UPSTREAM_H" --timeout-hours 24)
ids+=("${xlb_jobs##*$'\n'}")
merge_job=$(jobs timing-merge "$EXP" --model "$WINNER" --depends "${ids[@]}")
jobs report "$EXP" --with-timing --depends "$merge_job"
```

## Output

Under `exp/EXP/`, `timings/` holds one JSON object per CPU baseline, candidate, and XLB job. Each `nn-MODEL.json` contains two objects (CPU and CUDA). `timing-state/val.npz` is the native XLB checkpoint. Each record includes:

- Identity: `method`, `device`, `window: {condition_id, start, dt}` (seconds per saved step), `hardware: {instance_type, cpu_model, gpu_model}`.
- Protocol: `steps`, `batch_size`, `repetitions`, `cpu_threads`, `gpu_count`.
- Seconds: `setup_s`, `input_transfer_s`, `output_transfer_s`, `first_call_s`, `samples_s[20]`, `median_s`, `p95_s`. GPU weight placement is setup; input/output transfer refers to rollout data. XLB output transfer is the native final state, not 64 velocity frames.
- Method detail: baseline training IDs/size for trained baselines, candidate label/seed/training size, NN checkpoint URI, or XLB native step count and solver version.

The merge rejects missing/duplicate method-device records, unequal windows/cadences, missing hardware, incompatible protocols, and invalid samples/quantiles. `timing.json` contains `records[15]`, `window`, `network`, `hardware: {cpu, cuda}`, protocol fields, `nn_gpu_median_s`, and `autosim_cpu_median_s`. The report uses these last two for H4. Twenty repeats on one condition measure latency dispersion; they are not independent conditions for a significance test.
