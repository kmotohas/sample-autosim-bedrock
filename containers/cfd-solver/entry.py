"""AWS Batch array child: simulate one scenario and upload it to S3.

Environment (set by the job definition and the Step Functions override):
  DATA_BUCKET, RUN_ID, N_SCENARIOS, SEED, AWS_BATCH_JOB_ARRAY_INDEX
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import boto3

RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")


def main():
    run_id = os.environ["RUN_ID"]
    if not RUN_ID.fullmatch(run_id):
        sys.exit(f"invalid RUN_ID {run_id!r}")
    index = int(os.environ.get("AWS_BATCH_JOB_ARRAY_INDEX", "0"))
    total = int(os.environ["N_SCENARIOS"])
    seed = int(os.environ.get("SEED", "17"))
    out = Path("/work") / f"scenario_{index:04d}.npz"
    subprocess.run([sys.executable, "-m", "cfd.run_scenario", "--index", str(index),
                    "--n-scenarios", str(total), "--seed", str(seed), "--out", str(out)],
                   check=True, cwd="/opt/sim")
    s3 = boto3.client("s3")
    prefix = f"runs/{run_id}/scenarios/"
    for path in (out, out.with_suffix(".json")):
        s3.upload_file(str(path), os.environ["DATA_BUCKET"], prefix + path.name)
        print(f"uploaded s3://{os.environ['DATA_BUCKET']}/{prefix}{path.name}", flush=True)


if __name__ == "__main__":
    main()
