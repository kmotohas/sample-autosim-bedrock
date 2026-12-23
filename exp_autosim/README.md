# Confined-tunnel AutoSim adapter

Run `uv sync --frozen` here (Python 3.12). The builder needs AutoSim 0.1.1 on PATH,
Node >=22.13 and an evaluator prepared with `autosim setup --python 3.12 --installer uv`.

    uv run build_app.py --train-pool train_pool.npz --val val.npz --order condition_order.json --train-size 38 --app autosim

The order file is the NN trainer's JSON array of all train_pool condition IDs; its
first k entries determine the nested subset. Both splits use starts 0, 24, 48,
72; later frames are omitted so longer recordings cannot add validation windows.
The program must forecast all three channels, but the objective scores only u,v.

For the Batch image, leave AGENT unset to run v1. Otherwise set AGENT to
claude-opus, claude-fable or codex-astra and supply AWS_REGION, TRAIN_SIZE,
DATA_URI and OUT_URI. The source prefix must contain exactly the three named
inputs above (other keys are ignored). ITERATIONS defaults to 20 and AGENT_EFFORT
to high. Use a fresh output prefix per run. The job role still needs permission
for the chosen Bedrock model. Unknown usage is recorded as null, not zero.

    uv run predict.py --candidate candidate.py --train-pool train_pool.npz --order condition_order.json --train-size 38 --inputs test_id_inputs.npz --run-label search-1 --out predictions/autosim/search-1/test_id.npz

Use a separate Linux job with libseccomp, no network route, no credentials, and
no mounted validation or test targets. The predictor denies network socket
creation before importing the candidate; this is not a filesystem sandbox. Mount
only the selected candidate, training data, condition order and inputs-only NPZ.
Timings exclude disk I/O: `window_seconds` covers all scored windows;
`median_s`/`p95_s` cover 20 additional calls on the first window after scoring.
NumPy CPU timings do not establish GPU performance. Size RAM and ephemeral disk
for the selected pool, full validation split, and AutoSim's in-memory scaffold
and evaluator copies; only tiny cases are covered by the local tests.
