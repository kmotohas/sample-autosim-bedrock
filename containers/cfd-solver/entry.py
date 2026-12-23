"""AWS Batch array child: run one CFD case and upload its files to S3.

Environment (job definition + submit-time overrides):
  DATA_BUCKET, RUN_ID, AWS_BATCH_JOB_ARRAY_INDEX
  CASE_LIST (optional) = comma-separated case indices; array child k runs the k-th one
  MODE = v1 (default; demo pipeline) | pilot (stage 0a) | v2 (experiment data)
  v1:    N_SCENARIOS, SEED
  pilot: (index 0..59 selects corner x lattice speed x grid config)
  v2:    SPLIT (train_pool | val | test_id | test_ood_slant | test_ood_speed)
Every mode writes under s3://$DATA_BUCKET/runs/$RUN_ID/scenarios/.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import boto3

SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
SPLITS = {"train_pool", "val", "test_id", "test_ood_slant", "test_ood_speed"}


def run(args):
    print("running", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", *args], check=True, cwd="/opt/sim")


def main():
    run_id, mode = os.environ["RUN_ID"], os.environ.get("MODE", "v1")
    if not SAFE.fullmatch(run_id):
        sys.exit(f"invalid RUN_ID {run_id!r}")
    index = int(os.environ.get("AWS_BATCH_JOB_ARRAY_INDEX", "0"))
    if os.environ.get("CASE_LIST"):  # re-run selected indices: array child k runs CASE_LIST[k]
        index = [int(item) for item in os.environ["CASE_LIST"].split(",")][index]
    work = Path("/work/out")
    if mode == "v1":
        out = work / f"scenario_{index:04d}.npz"
        run(["cfd.run_scenario", "--index", str(index), "--n-scenarios", os.environ["N_SCENARIOS"],
             "--seed", os.environ.get("SEED", "17"), "--out", str(out)])
    elif mode == "pilot":
        run(["pilot.run_pilot", "--index", str(index), "--out-dir", str(work / "pilot")])
    elif mode == "v2":
        split = os.environ["SPLIT"]
        if split not in SPLITS:
            sys.exit(f"invalid SPLIT {split!r}")
        run(["cfd.run_scenario_v2", "--split", split, "--index", str(index), "--out", str(work / "v2")])
    else:
        sys.exit(f"invalid MODE {mode!r}")
    s3 = boto3.client("s3")
    prefix = f"runs/{run_id}/scenarios/"
    for path in sorted(work.rglob("*")):
        if path.is_file():
            key = prefix + path.relative_to(work).as_posix()
            s3.upload_file(str(path), os.environ["DATA_BUCKET"], key)
            print(f"uploaded s3://{os.environ['DATA_BUCKET']}/{key}", flush=True)


if __name__ == "__main__":
    main()
